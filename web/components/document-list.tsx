"use client";

import {
  ArrowRight,
  FileText,
  Inbox,
  Trash2,
  TriangleAlert,
} from "lucide-react";
import Link from "next/link";

import { LANGUAGE_LABELS, type Document } from "@/lib/types";
import { formatBytes, formatDate } from "@/lib/utils";

import { DocumentStatusBadge } from "./status-badges";
import { Button } from "./ui/button";

interface DocumentListProps {
  documents: Document[];
  isLoading: boolean;
  error: unknown;
  onRetry: () => void;
  onDelete?: (document: Document) => void;
}

export function DocumentList({
  documents,
  isLoading,
  error,
  onRetry,
  onDelete,
}: DocumentListProps) {
  if (isLoading) {
    return (
      <div
        role="status"
        aria-busy="true"
        aria-label="Loading documents"
        className="space-y-2 rounded-lg border border-line bg-panel p-4"
      >
        <span className="sr-only">Loading documents…</span>
        {[0, 1, 2].map((row) => (
          <div key={row} className="h-11 animate-pulse rounded bg-sunken" />
        ))}
      </div>
    );
  }

  if (error) {
    return (
      <div
        role="alert"
        className="rounded-lg border border-risk-critical/30 bg-panel p-6"
      >
        <p className="flex items-center gap-2 text-sm font-medium text-risk-critical">
          <TriangleAlert aria-hidden className="size-4" />
          Could not load documents
        </p>
        <p className="mt-1 text-sm text-muted">
          {error instanceof Error
            ? error.message
            : "The document list request failed."}
        </p>
        <Button size="sm" className="mt-3" onClick={onRetry}>
          Try again
        </Button>
      </div>
    );
  }

  if (documents.length === 0) {
    return (
      <div className="flex flex-col items-center gap-2 rounded-lg border border-line bg-panel px-6 py-12 text-center">
        <Inbox aria-hidden className="size-7 text-muted" />
        <p className="text-sm font-medium">No contracts yet</p>
        <p className="max-w-sm text-xs leading-relaxed text-muted">
          Upload a DOCX or PDF to extract clauses and review the playbook
          findings. Nothing is applied without your acceptance.
        </p>
      </div>
    );
  }

  return (
    <div className="min-w-0 overflow-hidden rounded-lg border border-line bg-panel">
      <div
        role="region"
        aria-label="Documents"
        tabIndex={0}
        className="relative min-w-0 overflow-x-auto focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-accent"
      >
        <table className="w-full min-w-[680px] text-sm">
          <caption className="sr-only">
            Documents with status, clause count, language, upload date, and
            actions
          </caption>
          <thead>
            <tr className="border-b border-line bg-panel-muted text-left text-[11px] uppercase tracking-wide text-muted">
              <th scope="col" className="px-4 py-2.5 font-medium">
                Document
              </th>
              <th scope="col" className="px-4 py-2.5 font-medium">
                Status
              </th>
              <th scope="col" className="px-4 py-2.5 text-right font-medium">
                Clauses
              </th>
              <th scope="col" className="px-4 py-2.5 font-medium">
                Language
              </th>
              <th scope="col" className="px-4 py-2.5 font-medium">
                Uploaded
              </th>
              <th scope="col" className="px-4 py-2.5">
                <span className="sr-only">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {documents.map((document) => {
              const actionLabel =
                document.status === "ready"
                  ? "Review"
                  : document.status === "failed"
                    ? "View error"
                    : "Progress";
              return (
                <tr
                  key={document.id}
                  className="transition-colors hover:bg-panel-muted/70"
                >
                  <td className="px-4 py-3">
                    <Link
                      href={`/documents/${document.id}/review`}
                      className="flex items-center gap-2.5"
                    >
                      <span className="grid size-8 shrink-0 place-items-center rounded-sm border border-line bg-panel-muted text-muted">
                        <FileText aria-hidden className="size-4" />
                      </span>
                      <span className="min-w-0">
                        <span className="block truncate font-medium text-ink">
                          {document.filename}
                        </span>
                        <span className="block text-xs text-muted">
                          {document.kind.toUpperCase()} ·{" "}
                          {formatBytes(document.sizeBytes)}
                        </span>
                      </span>
                    </Link>
                  </td>
                  <td className="px-4 py-3">
                    <DocumentStatusBadge status={document.status} />
                  </td>
                  <td className="px-4 py-3 text-right tabular-nums text-ink-soft">
                    {document.clauseCount}
                  </td>
                  <td className="px-4 py-3 text-ink-soft">
                    {LANGUAGE_LABELS[document.language]}
                  </td>
                  <td className="px-4 py-3 whitespace-nowrap text-ink-soft">
                    {formatDate(document.createdAt)}
                  </td>
                  <td className="px-4 py-3 text-right">
                    <div className="flex items-center justify-end gap-2">
                      <Link
                        href={`/documents/${document.id}/review`}
                        className="inline-flex min-h-6 items-center gap-1 rounded-sm px-1 text-xs font-medium text-accent-ink hover:underline"
                      >
                        {actionLabel}
                        <span className="sr-only"> {document.filename}</span>
                        <ArrowRight aria-hidden className="size-3.5" />
                      </Link>
                      {onDelete ? (
                        <button
                          type="button"
                          aria-label={`Delete ${document.filename}`}
                          onClick={() => onDelete(document)}
                          className="grid size-8 place-items-center rounded-sm text-muted transition-colors hover:bg-sunken hover:text-risk-critical"
                        >
                          <Trash2 aria-hidden className="size-4" />
                        </button>
                      ) : null}
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
