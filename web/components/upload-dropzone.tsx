"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  CircleCheck,
  Loader2,
  TriangleAlert,
  Upload,
} from "lucide-react";
import { useRouter } from "next/navigation";
import { useRef, useState, type DragEvent } from "react";

import { startAudit, uploadDocument, USE_MOCK } from "@/lib/api";
import { cn } from "@/lib/utils";

import { Button } from "./ui/button";

const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

function validate(file: File): string | null {
  const name = file.name.toLowerCase();
  if (!name.endsWith(".docx") && !name.endsWith(".pdf")) {
    return "Only .docx and .pdf files are supported. Scanned PDFs are rejected in v1.";
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return "This file is over the 25 MB limit. Split the contract or remove embedded images.";
  }
  return null;
}

export function UploadDropzone() {
  const inputRef = useRef<HTMLInputElement>(null);
  const queryClient = useQueryClient();
  const router = useRouter();
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [added, setAdded] = useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: uploadDocument,
    onSuccess: async (document) => {
      setAdded(document.filename);
      setError(null);
      void queryClient.invalidateQueries({ queryKey: ["documents"] });
      if (USE_MOCK) return;
      try {
        await startAudit(document.id);
        router.push(`/documents/${document.id}/review`);
      } catch (startError) {
        setError(
          startError instanceof Error
            ? startError.message
            : "The document uploaded, but the audit could not start.",
        );
      }
    },
    onError: (mutationError) => {
      setAdded(null);
      setError(
        mutationError instanceof Error
          ? mutationError.message
          : "The upload failed. Try again.",
      );
    },
  });

  const submit = (file: File | null | undefined) => {
    if (!file) return;
    const problem = validate(file);
    if (problem) {
      setAdded(null);
      setError(problem);
      return;
    }
    setError(null);
    setAdded(null);
    mutation.mutate(file);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    submit(event.dataTransfer.files.item(0));
  };

  return (
    <section
      aria-labelledby="upload-heading"
      className="rounded-lg border border-line bg-panel"
    >
      <div className="border-b border-line px-4 py-3">
        <h2 id="upload-heading" className="text-sm font-semibold">
          Upload a contract
        </h2>
        <p className="mt-0.5 text-xs text-muted">
          Extract clauses, run the playbook, review the redlines.
        </p>
      </div>

      <div className="p-4">
        <div
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={cn(
            "flex flex-col items-center gap-2 rounded-md border border-dashed px-4 py-7 text-center transition-colors",
            dragging
              ? "border-accent bg-accent-soft"
              : "border-line-strong bg-panel-muted",
          )}
        >
          <Upload aria-hidden className="size-6 text-muted" />
          <p className="text-sm font-medium">Drop a contract here</p>
          <p className="text-xs text-muted">DOCX or PDF · max 25 MB</p>
          <Button
            size="sm"
            onClick={() => inputRef.current?.click()}
            disabled={mutation.isPending}
          >
            {mutation.isPending ? (
              <Loader2 aria-hidden className="size-3.5 animate-spin" />
            ) : null}
            {mutation.isPending ? "Uploading…" : "Choose file"}
          </Button>
          <input
            ref={inputRef}
            type="file"
            accept=".docx,.pdf,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            className="sr-only"
            tabIndex={-1}
            onChange={(event) => {
              submit(event.target.files?.item(0));
              event.target.value = "";
            }}
          />
        </div>

        {error ? (
          <p
            role="alert"
            className="mt-3 flex items-start gap-1.5 text-xs leading-relaxed text-risk-critical"
          >
            <TriangleAlert aria-hidden className="mt-0.5 size-3.5 shrink-0" />
            {error}
          </p>
        ) : null}

        {added ? (
          <p
            role="status"
            className="mt-3 flex items-start gap-1.5 text-xs leading-relaxed text-risk-low"
          >
            <CircleCheck aria-hidden className="mt-0.5 size-3.5 shrink-0" />
            {added} added.{" "}
            {USE_MOCK
              ? "A simulated audit is running."
              : "Extraction and audit queued."}
          </p>
        ) : null}

        {USE_MOCK && !added && !error ? (
          <p className="mt-3 text-[11px] leading-relaxed text-muted">
            Mock mode: uploads are validated locally and audited with fixture
            findings. Set{" "}
            <code className="rounded bg-sunken px-1 py-0.5 font-mono text-[10px]">
              NEXT_PUBLIC_USE_MOCK=false
            </code>{" "}
            to call the Rust API.
          </p>
        ) : null}
      </div>
    </section>
  );
}
