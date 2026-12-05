"use client";

import {
  ChevronRight,
  FileText,
  Inbox,
  Trash2,
  TriangleAlert,
} from "lucide-react";
import Link from "next/link";

import { LANGUAGE_LABELS, type Document } from "@/lib/types";
import { formatBytes, formatDate, plural } from "@/lib/utils";

import { DocumentStatusBadge } from "./status-badges";
import { Button } from "./ui/button";

interface DocumentListProps {
  documents: Document[];
  isLoading: boolean;
  error: unknown;
  onRetry: () => void;
  onDelete?: (document: Document) => void;
}

function reviewLabel(status: Document["status"]) {
  switch (status) {
    case "ready":
      return "Review";
    case "failed":
      return "View error";
    default:
      return "Progress";
  }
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
        aria-label="Loading contracts"
        className="space-y-2 rounded-lg border border-line bg-panel p-4"
      >
        <span className="sr-only">Loading contracts…</span>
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
          Could not load contracts
        </p>
        <p className="mt-1 text-sm text-muted">
          {error instanceof Error
            ? error.message
            : "The contract list request failed."}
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
        <p className="text-sm font-medium">No reviews yet</p>
        <p className="max-w-sm text-xs leading-relaxed text-muted">
          Uploaded contracts appear here with their findings and decisions.
        </p>
      </div>
    );
  }

  return (
    <div className="min-w-0">
      <div className="hidden min-w-0 overflow-hidden rounded-lg border border-line bg-panel md:block">
        <div
          role="region"
          aria-label="Contracts"
          tabIndex={0}
          className="relative min-w-0 overflow-x-auto focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-accent"
        >
          <table className="w-full table-fixed text-sm">
            <caption className="sr-only">
              Contracts with status, clause count, language, upload date, and
              actions
            </caption>
            <thead>
              <tr className="border-b border-line bg-panel-muted text-left text-[11px] uppercase tracking-wide text-muted">
                <th scope="col" className="px-3 py-2.5 font-medium">
                  Document
                </th>
                <th
                  scope="col"
                  className="w-[7.5rem] px-3 py-2.5 font-medium"
                >
                  Status
                </th>
                <th
                  scope="col"
                  className="w-20 px-3 py-2.5 text-right font-medium"
                >
                  Clauses
                </th>
                <th
                  scope="col"
                  className="hidden w-[5.5rem] px-3 py-2.5 font-medium lg:table-cell"
                >
                  Language
                </th>
                <th
                  scope="col"
                  className="hidden w-[6.5rem] px-3 py-2.5 font-medium md:table-cell lg:hidden xl:table-cell"
                >
                  Uploaded
                </th>
                <th scope="col" className="w-[9.5rem] px-3 py-2.5">
                  <span className="sr-only">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {documents.map((document) => (
                <tr
                  key={document.id}
                  className="transition-colors hover:bg-panel-muted/70"
                >
                  <td className="px-3 py-3.5">
                    <Link
                      href={`/documents/${document.id}/review`}
                      title={document.filename}
                      className="group flex min-h-10 min-w-0 items-center gap-2.5 rounded-sm"
                    >
                      <span className="grid size-8 shrink-0 place-items-center rounded-md border border-line bg-panel-muted text-muted">
                        <FileText aria-hidden className="size-4" />
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="block truncate font-medium text-ink group-hover:underline">
                          {document.filename}
                        </span>
                        <span className="mt-0.5 block truncate text-xs text-muted">
                          {document.kind.toUpperCase()} ·{" "}
                          {formatBytes(document.sizeBytes)}
                          <span className="lg:hidden">
                            {" "}
                            · {LANGUAGE_LABELS[document.language]}
                          </span>
                        </span>
                        <span className="mt-0.5 hidden text-xs text-muted lg:block xl:hidden">
                          {formatDate(document.createdAt)}
                        </span>
                      </span>
                    </Link>
                  </td>
                  <td className="px-3 py-3.5">
                    <DocumentStatusBadge status={document.status} />
                  </td>
                  <td className="px-3 py-3.5 text-right tabular-nums text-ink-soft">
                    {document.clauseCount}
                  </td>
                  <td className="hidden px-3 py-3.5 text-ink-soft lg:table-cell">
                    {LANGUAGE_LABELS[document.language]}
                  </td>
                  <td className="hidden whitespace-nowrap px-3 py-3.5 text-ink-soft md:table-cell lg:hidden xl:table-cell">
                    {formatDate(document.createdAt)}
                  </td>
                  <td className="px-3 py-3.5">
                    <div className="flex items-center justify-end gap-1.5">
                      <Link
                        href={`/documents/${document.id}/review`}
                        className="inline-flex min-h-10 items-center gap-0.5 whitespace-nowrap rounded-sm px-1 text-xs font-medium text-accent-ink hover:underline"
                      >
                        {reviewLabel(document.status)}
                        <span className="sr-only">
                          {" "}
                          for {document.filename}
                        </span>
                        <ChevronRight aria-hidden className="size-3.5" />
                      </Link>
                      {onDelete ? (
                        <button
                          type="button"
                          aria-label={`Delete ${document.filename}`}
                          onClick={() => onDelete(document)}
                          className="grid size-9 shrink-0 place-items-center rounded-sm text-muted transition-colors hover:bg-sunken hover:text-risk-critical"
                        >
                          <Trash2 aria-hidden className="size-4" />
                        </button>
                      ) : null}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <ul role="list" className="flex flex-col gap-2.5 md:hidden">
        {documents.map((document) => (
          <li
            key={document.id}
            className="rounded-lg border border-line bg-panel p-4"
          >
            <div className="flex items-center gap-2">
              <Link
                href={`/documents/${document.id}/review`}
                title={document.filename}
                className="flex min-h-10 min-w-0 flex-1 items-center gap-3 rounded-sm"
              >
                <span className="grid size-9 shrink-0 place-items-center rounded-md border border-line bg-panel-muted text-muted">
                  <FileText aria-hidden className="size-4" />
                </span>
                <span className="min-w-0 flex-1 truncate text-sm font-medium text-ink">
                  {document.filename}
                </span>
              </Link>
              {onDelete ? (
                <button
                  type="button"
                  aria-label={`Delete ${document.filename}`}
                  onClick={() => onDelete(document)}
                  className="grid size-9 shrink-0 place-items-center rounded-md text-muted transition-colors hover:bg-sunken hover:text-risk-critical"
                >
                  <Trash2 aria-hidden className="size-4" />
                </button>
              ) : null}
            </div>

            <p className="mt-1.5 pl-12 text-xs leading-relaxed text-muted">
              <span className="block">
                {document.kind.toUpperCase()} ·{" "}
                {formatBytes(document.sizeBytes)}
              </span>
              <span className="block">
                {LANGUAGE_LABELS[document.language]} ·{" "}
                {formatDate(document.createdAt)}
              </span>
            </p>

            <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-2 border-t border-line pt-3">
              <DocumentStatusBadge status={document.status} />
              <span className="text-xs tabular-nums text-muted">
                {plural(document.clauseCount, "clause")}
              </span>
              <Link
                href={`/documents/${document.id}/review`}
                className="ml-auto -mr-2 inline-flex min-h-10 items-center gap-1 rounded-sm px-2 text-sm font-medium text-accent-ink hover:underline"
              >
                {reviewLabel(document.status)}
                <span className="sr-only"> for {document.filename}</span>
                <ChevronRight aria-hidden className="size-4" />
              </Link>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
