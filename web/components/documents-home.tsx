"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { Loader2, Trash2, TriangleAlert } from "lucide-react";
import { useState } from "react";

import { deleteDocument, listDocuments, USE_MOCK } from "@/lib/api";
import type { Document } from "@/lib/types";
import { plural } from "@/lib/utils";

import { DocumentList } from "./document-list";
import { Button } from "./ui/button";
import { Dialog } from "./ui/dialog";
import { UploadDropzone } from "./upload-dropzone";

export function DocumentsHome() {
  // Local-first: the list is IndexedDB, so live mode needs no polling. Mock
  // mode keeps its simulated audit polling so progress still advances.
  const query = useQuery({
    queryKey: ["documents"],
    queryFn: listDocuments,
    refetchInterval: (current) => {
      if (!USE_MOCK) return false;
      const documents = current.state.data;
      const busy = documents?.some(
        (document) =>
          document.status === "uploading" ||
          document.status === "extracting" ||
          document.status === "auditing",
      );
      return busy ? 1000 : false;
    },
  });

  const documents = query.data ?? [];
  const clauseCount = documents.reduce(
    (total, document) => total + document.clauseCount,
    0,
  );

  const [deleteTarget, setDeleteTarget] = useState<Document | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const deleteMutation = useMutation({
    mutationFn: (document: Document) => deleteDocument(document.id),
    onSuccess: () => {
      setDeleteTarget(null);
      setDeleteError(null);
      void query.refetch();
    },
    onError: (error) => {
      setDeleteError(
        error instanceof Error
          ? error.message
          : "The contract could not be deleted.",
      );
    },
  });

  const requestDelete = (document: Document) => {
    setDeleteError(null);
    setDeleteTarget(document);
  };

  const closeDelete = () => {
    if (deleteMutation.isPending) return;
    setDeleteTarget(null);
    setDeleteError(null);
  };

  return (
    <div className="flex flex-col gap-8">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[28px] font-semibold leading-tight tracking-[-0.025em] md:text-[32px]">
            Contracts
          </h1>
          <p className="mt-2 max-w-[64ch] text-[15px] leading-6 text-muted">
            Upload a contract, run the versioned playbook, and review every
            redline before it reaches the counterparty.
          </p>
        </div>
        <p
          role="status"
          aria-live="polite"
          className="flex items-center gap-2 text-xs tabular-nums text-muted"
        >
          {query.isFetching && !query.isLoading ? (
            <Loader2 aria-hidden className="size-3.5 animate-spin" />
          ) : null}
          {query.isLoading
            ? "Loading contracts…"
            : `${plural(documents.length, "contract")} · ${plural(
                clauseCount,
                "clause",
              )}`}
        </p>
      </header>

      <UploadDropzone />

      <section
        aria-labelledby="documents-heading"
        className="flex min-w-0 flex-col gap-3"
      >
        <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
          <h2
            id="documents-heading"
            className="text-[15px] font-semibold tracking-[-0.01em]"
          >
            Recent contracts
          </h2>
          <p className="text-xs text-muted">Newest first</p>
        </div>
        <DocumentList
          documents={documents}
          isLoading={query.isLoading}
          error={query.error}
          onRetry={() => {
            void query.refetch();
          }}
          onDelete={USE_MOCK ? undefined : requestDelete}
        />
      </section>

      <Dialog
        open={deleteTarget !== null}
        onClose={closeDelete}
        title="Delete this contract?"
        description={
          deleteTarget
            ? `${deleteTarget.filename} · ${plural(
                deleteTarget.clauseCount,
                "clause",
              )}`
            : undefined
        }
        footer={
          <>
            <Button
              variant="secondary"
              onClick={closeDelete}
              disabled={deleteMutation.isPending}
            >
              Cancel
            </Button>
            <Button
              variant="danger"
              disabled={deleteMutation.isPending}
              onClick={() => {
                if (deleteTarget) deleteMutation.mutate(deleteTarget);
              }}
            >
              {deleteMutation.isPending ? (
                <Loader2 aria-hidden className="size-4 animate-spin" />
              ) : (
                <Trash2 aria-hidden className="size-4" />
              )}
              {deleteMutation.isPending ? "Deleting…" : "Delete contract"}
            </Button>
          </>
        }
      >
        <p className="text-sm leading-relaxed text-ink-soft">
          The contract, its analysis, and every decision you made are removed
          from this browser. The original file is not affected. This cannot be
          undone.
        </p>
        {deleteError ? (
          <p
            role="alert"
            className="mt-3 flex items-start gap-2 rounded-md border border-risk-critical/25 bg-risk-critical-soft px-3 py-2 text-xs leading-relaxed text-risk-critical"
          >
            <TriangleAlert aria-hidden className="mt-0.5 size-3.5 shrink-0" />
            {deleteError}
          </p>
        ) : null}
      </Dialog>
    </div>
  );
}
