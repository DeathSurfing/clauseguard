import { ApiError } from "./errors";
import { requestBlob } from "./http";
import {
  effectiveReplacement,
  isAppliedStatus,
  withResolvedConflict,
  withUpdatedFinding,
} from "./review";
import type {
  AuditJob,
  ClauseGroup,
  Document,
  Finding,
  FindingPatch,
  Language,
  PdfRect,
  Playbook,
  ReviewPayload,
} from "./types";

/**
 * The browser is the source of truth. Every document, its original bytes, the
 * playbook snapshot used to analyze it, and the user's decisions live in
 * IndexedDB. The API only analyzes and renders exports; it keeps no state.
 */

const LOCAL_DB_NAME = "clauseguard-local";
const DB_VERSION = 1;
const DOCUMENTS = "documents";
const META = "meta";
const PLAYBOOK_KEY = "playbook";
const DOCX_MIME =
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
const PDF_MIME = "application/pdf";

/** One analyzed contract, exactly as it is stored for this browser. */
export interface LocalDocumentRecord {
  /** Client UUID; also the id of the synthetic succeeded job. */
  id: string;
  filename: string;
  kind: "docx" | "pdf";
  sizeBytes: number;
  sha256: string;
  language: Language;
  createdAt: string;
  updatedAt: string;
  /** Original DOCX or PDF bytes, replayed to the stateless export endpoint. */
  bytes: ArrayBuffer;
  model: string;
  /** Playbook snapshot at analysis time. */
  playbook: Playbook;
  /** Clauses and their findings, including every decision. */
  groups: ClauseGroup[];
  /** The analysis has already finished, so the job is a succeeded record. */
  job: AuditJob;
}

interface CachedPlaybook {
  key: typeof PLAYBOOK_KEY;
  playbook: Playbook;
  cachedAt: string;
}

/** Accepted or edited redlines in the shape `POST /v1/export.docx` reads. */
interface ExportRedline {
  ordinal: number;
  heading_anchors: string[];
  body_anchors: string[];
  replacement: string;
}

/** One page's highlights for an accepted redline, as `/v1/export.pdf` reads. */
interface ExportAnnotation {
  page: number;
  rects: Omit<PdfRect, "page">[];
  title: string;
  replacement: string;
  rule_id: string;
}

function requireIndexedDb(): void {
  if (typeof indexedDB === "undefined") {
    throw new ApiError(
      "storage_unavailable",
      "Browser storage is unavailable. Open ClauseGuard in a browser with IndexedDB enabled.",
    );
  }
}

function isQuotaError(error: unknown): boolean {
  if (typeof error !== "object" || error === null) return false;
  const name = (error as { name?: unknown }).name;
  return (
    name === "QuotaExceededError" || name === "NS_ERROR_DOM_QUOTA_REACHED"
  );
}

function storageError(error: unknown, action: string): ApiError {
  if (isQuotaError(error)) {
    return new ApiError(
      "storage_full",
      "Browser storage is full. Free space or clear this site's storage, then upload the contract again.",
    );
  }
  const detail =
    error instanceof Error && error.message
      ? ` ${error.message}`
      : "";
  return new ApiError(
    "storage_failed",
    `Could not ${action} in this browser.${detail}`.trim(),
  );
}

let dbPromise: Promise<IDBDatabase> | null = null;

function openDb(): Promise<IDBDatabase> {
  requireIndexedDb();
  if (dbPromise) return dbPromise;

  const opening = new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open(LOCAL_DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(DOCUMENTS)) {
        const documents = db.createObjectStore(DOCUMENTS, { keyPath: "id" });
        documents.createIndex("updatedAt", "updatedAt");
      }
      if (!db.objectStoreNames.contains(META)) {
        db.createObjectStore(META, { keyPath: "key" });
      }
    };
    request.onsuccess = () => {
      const db = request.result;
      db.onversionchange = () => {
        db.close();
        dbPromise = null;
      };
      resolve(db);
    };
    request.onerror = () => reject(storageError(request.error, "open local storage"));
  });

  dbPromise = opening;
  opening.catch(() => {
    dbPromise = null;
  });
  return opening;
}

function transact<T>(
  storeName: string,
  mode: IDBTransactionMode,
  action: (store: IDBObjectStore) => IDBRequest<T>,
  what: string,
): Promise<T> {
  return openDb().then(
    (db) =>
      new Promise<T>((resolve, reject) => {
        const tx = db.transaction(storeName, mode);
        const request = action(tx.objectStore(storeName));
        tx.oncomplete = () => resolve(request.result);
        tx.onerror = () =>
          reject(storageError(tx.error ?? request.error, what));
        tx.onabort = () =>
          reject(storageError(tx.error ?? request.error, what));
      }),
  );
}

/** Project a stored record into the list/review `Document` shape. */
export function toLocalDocument(record: LocalDocumentRecord): Document {
  return {
    id: record.id,
    filename: record.filename,
    kind: record.kind,
    sizeBytes: record.sizeBytes,
    sha256: record.sha256,
    language: record.language,
    status: "ready",
    clauseCount: record.groups.length,
    playbookVersion: record.playbook.version,
    createdAt: record.createdAt,
    latestJobId: record.job.id,
    errorCode: null,
    errorMessage: null,
  };
}

function reviewPayload(record: LocalDocumentRecord): ReviewPayload {
  const ruleIds = new Set(
    record.groups.flatMap((group) =>
      group.findings.map((finding) => finding.ruleId),
    ),
  );
  return {
    document: toLocalDocument(record),
    job: record.job,
    model: record.model,
    playbook: {
      version: record.playbook.version,
      jurisdiction: record.playbook.jurisdiction,
      disclaimer: record.playbook.disclaimer,
    },
    rules: record.playbook.rules.filter((rule) => ruleIds.has(rule.id)),
    groups: record.groups,
  };
}

function missingDocument(): ApiError {
  return new ApiError(
    "not_found",
    "This document is not stored in this browser. Upload it again.",
  );
}

export async function listLocalDocuments(): Promise<Document[]> {
  requireIndexedDb();
  const records = await transact<LocalDocumentRecord[]>(
    DOCUMENTS,
    "readonly",
    (store) => store.getAll(),
    "list stored documents",
  );
  return records
    .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))
    .map(toLocalDocument);
}

export async function getLocalDocument(
  id: string,
): Promise<LocalDocumentRecord | null> {
  requireIndexedDb();
  const record = await transact<LocalDocumentRecord | undefined>(
    DOCUMENTS,
    "readonly",
    (store) => store.get(id),
    "read the document",
  );
  if (!record) return null;
  // Documents analyzed before clause types were added have no `clauseType`.
  return {
    ...record,
    groups: record.groups.map((group) => ({
      ...group,
      clauseType: group.clauseType ?? null,
    })),
  };
}

export async function saveLocalDocument(
  record: LocalDocumentRecord,
): Promise<void> {
  requireIndexedDb();
  await transact<IDBValidKey>(
    DOCUMENTS,
    "readwrite",
    (store) => store.put(record),
    "save the document",
  );
}

export async function deleteLocalDocument(id: string): Promise<void> {
  requireIndexedDb();
  await transact<undefined>(
    DOCUMENTS,
    "readwrite",
    (store) => store.delete(id),
    "delete the document",
  );
}

export async function localReview(documentId: string): Promise<ReviewPayload> {
  requireIndexedDb();
  const record = await getLocalDocument(documentId);
  if (!record) throw missingDocument();
  return reviewPayload(record);
}

export async function updateLocalFinding(
  documentId: string,
  findingId: string,
  patch: FindingPatch,
): Promise<Finding> {
  requireIndexedDb();
  const record = await getLocalDocument(documentId);
  if (!record) throw missingDocument();

  const next = withUpdatedFinding(reviewPayload(record), findingId, patch);
  const finding = next.groups
    .flatMap((group) => group.findings)
    .find((item) => item.id === findingId);
  if (!finding) {
    throw new ApiError("not_found", "This finding is not in this browser.");
  }

  await saveLocalDocument({
    ...record,
    groups: next.groups,
    updatedAt: new Date().toISOString(),
  });
  return finding;
}

export async function resolveLocalConflict(
  documentId: string,
  clauseId: string,
  findingId: string,
): Promise<ReviewPayload> {
  requireIndexedDb();
  const record = await getLocalDocument(documentId);
  if (!record) throw missingDocument();
  if (!record.groups.some((group) => group.clause.id === clauseId)) {
    throw new ApiError("not_found", "This clause is not in this browser.");
  }

  const next = withResolvedConflict(
    reviewPayload(record),
    clauseId,
    findingId,
  );
  const saved: LocalDocumentRecord = {
    ...record,
    groups: next.groups,
    updatedAt: new Date().toISOString(),
  };
  await saveLocalDocument(saved);
  return reviewPayload(saved);
}

function exportRedlines(groups: ClauseGroup[]): ExportRedline[] {
  const redlines: ExportRedline[] = [];
  for (const group of groups) {
    const applied = group.findings.find(
      (finding) =>
        finding.decision === "redline" && isAppliedStatus(finding.status),
    );
    if (!applied) continue;
    const replacement = effectiveReplacement(applied);
    if (!replacement) continue;
    redlines.push({
      ordinal: group.clause.ordinal,
      heading_anchors: group.clause.headingAnchors,
      body_anchors: group.clause.bodyAnchors,
      replacement,
    });
  }
  return redlines;
}

/**
 * Turn accepted PDF redlines into page annotations. One clause can cover rects
 * on several pages, so its rectangles are grouped by page first.
 */
function exportAnnotations(groups: ClauseGroup[]): ExportAnnotation[] {
  const annotations: ExportAnnotation[] = [];
  for (const group of groups) {
    const applied = group.findings.find(
      (finding) =>
        finding.decision === "redline" && isAppliedStatus(finding.status),
    );
    if (!applied) continue;
    const replacement = effectiveReplacement(applied);
    if (!replacement) continue;

    const byPage = new Map<number, Omit<PdfRect, "page">[]>();
    for (const rect of group.clause.pdf?.rects ?? []) {
      const rects = byPage.get(rect.page) ?? [];
      rects.push({
        left: rect.left,
        bottom: rect.bottom,
        right: rect.right,
        top: rect.top,
      });
      byPage.set(rect.page, rects);
    }
    for (const [page, rects] of byPage) {
      annotations.push({
        page,
        rects,
        title: applied.ruleTitle,
        replacement,
        rule_id: applied.ruleId,
      });
    }
  }
  return annotations;
}

function noAcceptedRedlines(): ApiError {
  return new ApiError(
    "no_accepted_redlines",
    "Accept or edit at least one redline before exporting.",
  );
}

/**
 * Send the stored bytes and the accepted redlines to the stateless export
 * endpoint. DOCX returns native tracked changes; PDF returns the original pages
 * with the accepted redlines highlighted.
 */
export async function exportLocalDocument(documentId: string): Promise<Blob> {
  requireIndexedDb();
  const record = await getLocalDocument(documentId);
  if (!record) throw missingDocument();

  const body = new FormData();
  const mime = record.kind === "pdf" ? PDF_MIME : DOCX_MIME;
  body.append(
    "file",
    new Blob([record.bytes], { type: mime }),
    record.filename,
  );

  if (record.kind === "pdf") {
    const annotations = exportAnnotations(record.groups);
    if (annotations.length === 0) throw noAcceptedRedlines();
    body.append("annotations", JSON.stringify(annotations));
    return requestBlob("/export.pdf", { method: "POST", body });
  }

  const redlines = exportRedlines(record.groups);
  if (redlines.length === 0) throw noAcceptedRedlines();
  body.append("redlines", JSON.stringify(redlines));
  return requestBlob("/export.docx", { method: "POST", body });
}

export async function cachePlaybook(playbook: Playbook): Promise<void> {
  requireIndexedDb();
  const entry: CachedPlaybook = {
    key: PLAYBOOK_KEY,
    playbook,
    cachedAt: new Date().toISOString(),
  };
  await transact<IDBValidKey>(
    META,
    "readwrite",
    (store) => store.put(entry),
    "cache the playbook",
  );
}

export async function cachedPlaybook(): Promise<Playbook | null> {
  requireIndexedDb();
  const entry = await transact<CachedPlaybook | undefined>(
    META,
    "readonly",
    (store) => store.get(PLAYBOOK_KEY),
    "read the cached playbook",
  );
  return entry?.playbook ?? null;
}
