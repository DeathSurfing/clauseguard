import type {
  ApiAnalyzeResponse,
  ApiLocalBatch,
  ApiLocalPrepareResponse,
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
const WORKER_URL = "/local-inference-worker.js?v=3";

export function supportsLocalInference(): boolean {
  return typeof navigator !== "undefined" && "gpu" in navigator;
}

export type LocalWorkerProgress =
  | { type: "download"; loaded: number; total: number }
  | { type: "initializing" }
  | { type: "ready" }
  | { type: "progress"; done: number; total: number };

export interface LocalOutput {
  logits: Float32Array;
  act_logits: Float32Array;
}

export interface LocalRunOptions {
  signal?: AbortSignal;
  onProgress?: (progress: LocalWorkerProgress) => void;
}

/** Ask the server to tokenize the document and build the Laya batch. */
export function prepareLocal(
  file: File,
  signal?: AbortSignal,
): Promise<ApiLocalPrepareResponse> {
  const body = new FormData();
  body.append("file", file);
  return request<ApiLocalPrepareResponse>("/analyze/local/prepare", {
    method: "POST",
    body,
    signal,
  });
}

/** Send the logits back to the server, which applies the playbook and builds findings. */
export function completeLocal(
  batchId: string,
  logits: Float32Array,
  actLogits: Float32Array,
  signal?: AbortSignal,
): Promise<ApiAnalyzeResponse> {
  return request<ApiAnalyzeResponse>("/analyze/local/complete", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      batch_id: batchId,
      logits: Array.from(logits),
      act_logits: Array.from(actLogits),
    }),
    signal,
  });
}

/**
 * Run one prepared batch in the browser. The worker downloads and caches the
 * on-device model, creates the WebGPU session, and returns the raw logits.
 */
export function runLocalBatch(
  batch: ApiLocalBatch,
  options: LocalRunOptions = {},
): Promise<LocalOutput> {
  return new Promise((resolve, reject) => {
    if (!supportsLocalInference()) {
      reject(new ApiError("webgpu_unavailable", "WebGPU is not available."));
      return;
    }

    const worker = new Worker(WORKER_URL);
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      options.signal?.removeEventListener("abort", onAbort);
      worker.terminate();
    };
    const fail = (error: ApiError) => {
      finish();
      reject(error);
    };
    const onAbort = () => {
      fail(new ApiError("cancelled", "The analysis was cancelled."));
    };

    if (options.signal?.aborted) {
      onAbort();
      return;
    }
    options.signal?.addEventListener("abort", onAbort, { once: true });

    worker.onmessage = (event: MessageEvent) => {
      const message = event.data as
        | { type: "download"; loaded: number; total: number }
        | { type: "initializing" }
        | { type: "ready" }
        | { type: "progress"; done: number; total: number }
        | { type: "result"; logits: Float32Array; act_logits: Float32Array }
        | { type: "error"; message: string };
      if (message.type === "download") {
        options.onProgress?.(message);
      } else if (message.type === "progress") {
        options.onProgress?.(message);
      } else if (message.type === "initializing" || message.type === "ready") {
        options.onProgress?.(message);
      } else if (message.type === "result") {
        finish();
        resolve({ logits: message.logits, act_logits: message.act_logits });
      } else if (message.type === "error") {
        fail(new ApiError("local_inference_failed", message.message));
      }
    };
    worker.onerror = () => {
      fail(
        new ApiError(
          "local_inference_failed",
          "The on-device model could not start. The server path will be used.",
        ),
      );
    };

    worker.postMessage({ type: "run", modelUrl: LOCAL_MODEL_URL, batch });
  });
}
