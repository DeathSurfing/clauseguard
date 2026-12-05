"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";

import { deleteDocument, listDocuments, USE_MOCK } from "@/lib/api";
import type { Document } from "@/lib/types";
import { plural } from "@/lib/utils";

import { DocumentList } from "./document-list";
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

  const deleteMutation = useMutation({
    mutationFn: (document: Document) => deleteDocument(document.id),
    onSuccess: () => {
      void query.refetch();
    },
    onError: (deleteError) => {
      window.alert(
        deleteError instanceof Error
          ? deleteError.message
          : "The document could not be deleted.",
      );
    },
  });

  const requestDelete = (document: Document) => {
    if (
      window.confirm(
        `Delete ${document.filename} from this browser? This cannot be undone.`,
      )
    ) {
      deleteMutation.mutate(document);
    }
  };

  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Contracts</h1>
          <p className="mt-1 max-w-2xl text-sm leading-relaxed text-muted">
            Upload a contract, run the versioned playbook, and review each
            redline before it reaches the counterparty.
          </p>
        </div>
        <p
          role="status"
          aria-live="polite"
          className="flex items-center gap-2 text-xs text-muted"
        >
          {query.isFetching && !query.isLoading ? (
            <Loader2 aria-hidden className="size-3.5 animate-spin" />
          ) : null}
          {query.isLoading
            ? "Loading documents…"
            : `${plural(documents.length, "document")} · ${plural(
                clauseCount,
                "clause",
              )}`}
        </p>
      </header>

      <div className="grid min-w-0 gap-6 lg:grid-cols-[minmax(0,1fr)_360px] lg:items-start">
        <section
          aria-labelledby="documents-heading"
          className="flex min-w-0 flex-col gap-3"
        >
          <div className="flex items-baseline justify-between gap-3">
            <h2 id="documents-heading" className="text-sm font-semibold">
              Recent documents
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

        <UploadDropzone />
      </div>
    </div>
  );
}
