"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  CircleCheck,
  Info,
  Loader2,
  TriangleAlert,
  Upload,
} from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState, type DragEvent } from "react";

import {
  isUploadCancelled,
  uploadDocument,
  USE_MOCK,
  type AnalysisProgress,
} from "@/lib/api";
import {
  LOCAL_INFERENCE_ENABLED,
  supportsLocalInference,
} from "@/lib/local-inference";
import { cn } from "@/lib/utils";

import { Button } from "./ui/button";
import { Progress } from "./ui/progress";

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

function analysisStatus(progress: AnalysisProgress | null): string {
  if (progress?.phase === "download") {
    return `Downloading the on-device model ${progress.downloadPercent ?? 0}%`;
  }
  if (progress?.phase === "inference") {
    if (progress.clauses > 0) {
      return `Running on your device: clause ${progress.clause} of ${progress.clauses}`;
    }
    return "Starting the on-device model…";
  }
  if (!progress || progress.clauses === 0) return "Starting the analysis…";
  return `Analyzing clause ${progress.clause} of ${progress.clauses}, rule ${progress.rule} of ${progress.rules}`;
}

function analysisPercent(progress: AnalysisProgress | null): number {
  if (progress?.phase === "download") return progress.downloadPercent ?? 0;
  if (!progress || progress.total === 0) return 0;
  return Math.min(100, Math.round((progress.done / progress.total) * 100));
}

function uploadError(error: unknown): string {
  return error instanceof Error
    ? error.message
    : "The upload failed. Try again.";
}

export function UploadDropzone() {
  const inputRef = useRef<HTMLInputElement>(null);
  const panelRef = useRef<HTMLElement>(null);
  const queryClient = useQueryClient();
  const router = useRouter();
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [added, setAdded] = useState<string | null>(null);
  const [progress, setProgress] = useState<AnalysisProgress | null>(null);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [localNotice, setLocalNotice] = useState<string | null>(null);
  const [browserHint, setBrowserHint] = useState<string | null>(null);
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!LOCAL_INFERENCE_ENABLED || supportsLocalInference()) return;
    const firefox = /firefox/i.test(navigator.userAgent);
    setBrowserHint(
      firefox
        ? "Firefox has WebGPU behind a flag. Enable dom.webgpu.enabled in about:config, or use Chrome or Edge. This browser will use the server."
        : "On-device analysis needs WebGPU. Use Chrome or Edge. This browser will use the server.",
    );
  }, []);

  const mutation = useMutation({
    mutationFn: (file: File) => {
      const controller = new AbortController();
      controllerRef.current = controller;
      return uploadDocument(file, {
        signal: controller.signal,
        onProgress: setProgress,
        onFallback: (reason) =>
          setLocalNotice(
            reason.length > 120 ? `${reason.slice(0, 120)}…` : reason,
          ),
      });
    },
    onSuccess: (document) => {
      setAdded(document.filename);
      setError(null);
      void queryClient.invalidateQueries({ queryKey: ["documents"] });
      if (USE_MOCK) return;
      router.push(`/documents/${document.id}/review`);
    },
    onError: (mutationError) => {
      setAdded(null);
      if (isUploadCancelled(mutationError)) {
        setError(null);
        return;
      }
      setError(uploadError(mutationError));
    },
    onSettled: () => {
      controllerRef.current = null;
      setProgress(null);
    },
  });

  useEffect(() => {
    if (!mutation.isPending) {
      setElapsedSeconds(0);
      return;
    }
    const startedAt = mutation.submittedAt || Date.now();
    const tick = () =>
      setElapsedSeconds(
        Math.max(0, Math.floor((Date.now() - startedAt) / 1000)),
      );
    tick();
    const timer = setInterval(tick, 1000);
    return () => clearInterval(timer);
  }, [mutation.isPending, mutation.submittedAt]);

  // Leaving the page abandons the upload: aborting deletes the server job and
  // prevents a late success from navigating away from where the user went.
  useEffect(() => () => controllerRef.current?.abort(), []);

  const submit = (file: File | null | undefined) => {
    if (!file || mutation.isPending) return;
    const problem = validate(file);
    if (problem) {
      setAdded(null);
      setError(problem);
      return;
    }
    setError(null);
    setAdded(null);
    setProgress(null);
    setElapsedSeconds(0);
    setLocalNotice(null);
    mutation.mutate(file);
  };

  const cancel = () => {
    controllerRef.current?.abort();
    // The progress region unmounts, so keep keyboard focus in the panel.
    panelRef.current?.focus({ preventScroll: true });
  };

  const showProgress = mutation.isPending && !USE_MOCK;
  const percent = analysisPercent(progress);

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    submit(event.dataTransfer.files.item(0));
  };

  return (
    <section
      ref={panelRef}
      aria-labelledby="upload-heading"
      tabIndex={-1}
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
          <p className="text-xs text-muted">
            DOCX or PDF · max 25 MB · text-based PDFs only
          </p>
          <Button
            size="sm"
            onClick={() => inputRef.current?.click()}
            disabled={mutation.isPending}
          >
            {mutation.isPending ? (
              <Loader2 aria-hidden className="size-3.5 animate-spin" />
            ) : null}
            {mutation.isPending
              ? USE_MOCK
                ? "Uploading…"
                : "Processing…"
              : "Choose file"}
          </Button>
          <input
            ref={inputRef}
            type="file"
            aria-label="Choose a contract to upload"
            accept=".docx,.pdf,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            className="sr-only"
            tabIndex={-1}
            onChange={(event) => {
              submit(event.target.files?.item(0));
              event.target.value = "";
            }}
          />
        </div>

        {showProgress ? (
          <div
            role="group"
            aria-label="Contract analysis"
            tabIndex={0}
            className="mt-3 rounded-md border border-line bg-panel-muted px-3 py-3"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5 text-sm font-medium text-ink">
                <Loader2
                  aria-hidden
                  className="size-3.5 shrink-0 self-center animate-spin text-accent"
                />
                <span aria-live="polite">{analysisStatus(progress)}</span>
                <span className="text-xs font-normal tabular-nums text-muted">
                  {elapsedSeconds}s elapsed
                </span>
              </p>
              <Button variant="secondary" size="sm" onClick={cancel}>
                Cancel
              </Button>
            </div>
            <Progress
              value={percent}
              max={100}
              label={
                progress?.phase === "download"
                  ? "On-device model download progress"
                  : "Contract analysis progress"
              }
              className="mt-2.5 h-2"
            />
            {progress?.phase ? (
              <p className="mt-1.5 text-[11px] leading-relaxed text-muted">
                The model downloads once and stays cached in this browser.
              </p>
            ) : null}
          </div>
        ) : null}

        {localNotice || browserHint ? (
          <p
            role="status"
            className="mt-3 flex items-start gap-1.5 text-[11px] leading-relaxed text-muted"
          >
            <Info aria-hidden className="mt-0.5 size-3.5 shrink-0" />
            {localNotice
              ? `On-device analysis was unavailable (${localNotice}). This result came from the server.`
              : browserHint}
          </p>
        ) : null}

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
              : "Analyzed and saved in this browser."}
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
