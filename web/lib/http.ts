import { ApiError } from "./errors";

/**
 * Same-origin transport for the stateless Rust API. The browser rewrite in
 * `next.config.ts` sends `/backend/*` to the API process.
 */
const API_BASE = "/backend/v1";

interface ErrorEnvelope {
  error?: string;
  message?: string;
}

async function failure(response: Response): Promise<ApiError> {
  const envelope = (await response
    .json()
    .catch(() => null)) as ErrorEnvelope | null;
  return new ApiError(
    envelope?.error ?? "request_failed",
    envelope?.message ?? `The request failed with status ${response.status}.`,
  );
}

export async function request<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) throw await failure(response);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export async function requestBlob(
  path: string,
  init?: RequestInit,
): Promise<Blob> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) throw await failure(response);
  return response.blob();
}
