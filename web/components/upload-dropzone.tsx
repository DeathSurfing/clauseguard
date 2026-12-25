"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  CircleCheck,
  Cpu,
  FileDiff,
  Info,
  Loader2,
  LockKeyhole,
  ShieldCheck,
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
  LOCAL_MODEL_URL,
  supportsLocalInference,
} from "@/lib/local-inference";
import { cn, plural } from "@/lib/utils";

import { Button } from "./ui/button";
import { Progress } from "./ui/progress";

const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

type DeviceState = "checking" | "ready" | "cached" | "unsupported" | "firefox";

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
    return "Downloading the on-device model";
  }
  if (progress?.phase === "loading") return "Starting the on-device model";
  if (!progress || progress.clauses === 0) return "Preparing the contract";
  if (progress.phase === "classify") {
    return `Finding the type of clause ${progress.clause} of ${progress.clauses}`;
  }
  if (progress.clause === 0) return "Checking the rules that apply";
  return `Checking clause ${progress.clause} of ${progress.clauses}, rule ${progress.rule} of ${progress.rules}`;
}

function analysisPercent(progress: AnalysisProgress | null): number {
  if (!progress || progress.total === 0) return 0;
  return Math.min(100, Math.round((progress.done / progress.total) * 100));
}

function uploadError(error: unknown): string {
  return error instanceof Error
    ? error.message
    : "The upload failed. Try again.";
}

const TRUST_POINTS = [
  {
    icon: LockKeyhole,
    title: "Local-first",
    body: "Contracts and decisions are stored in this browser, not on a server.",
  },
  {
    icon: FileDiff,
    title: "Native redlines",
    body: "DOCX exports use real Word tracked changes, ready for the counterparty.",
  },
  {
    icon: ShieldCheck,
    title: "No account",
    body: "No sign-in and no server-side document storage. Nothing is applied without your review.",
  },
] as const;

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
  const [device, setDevice] = useState<DeviceState>("checking");
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!LOCAL_INFERENCE_ENABLED) return;
    if (!supportsLocalInference()) {
      setDevice(
        /firefox/i.test(navigator.userAgent) ? "firefox" : "unsupported",
      );
      return;
    }
    let active = true;
    if (typeof caches === "undefined") {
      setDevice("ready");
      return;
    }
    // The worker stores the model under the model URL. If it is already here,
    // the first run will not re-download it.
    caches
      .match(LOCAL_MODEL_URL)
      .then((cached) => {
        if (active) setDevice(cached ? "cached" : "ready");
      })
      .catch(() => {
        if (active) setDevice("ready");
      });
    return () => {
      active = false;
    };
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
      className="overflow-hidden rounded-xl border border-line bg-panel shadow-[0_1px_2px_rgb(21_23_28/0.03)] outline-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
    >
      <div className="p-3 sm:p-4">
        <div
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={cn(
            "flex flex-col gap-4 rounded-lg border-2 border-dashed px-4 py-5 transition-colors sm:flex-row sm:items-center sm:justify-between sm:px-5",
            dragging
              ? "border-accent bg-accent-soft/70"
              : "border-line-strong/80 bg-panel-muted/60",
          )}
        >
          <div className="flex items-start gap-3.5">
            <span
              aria-hidden
              className="mt-0.5 grid size-10 shrink-0 place-items-center rounded-lg border border-accent/12 bg-accent-soft text-accent-ink"
            >
              <Upload className="size-5" strokeWidth={1.9} />
            </span>
            <div className="min-w-0">
              <h2
                id="upload-heading"
                className="text-[17px] font-semibold tracking-[-0.01em]"
              >
                Start a new review
              </h2>
              <p className="mt-1 text-sm leading-5 text-muted">
                Drop a contract here, or choose a file. Each clause is matched
                to a type, then checked against the rules for that type.
              </p>
              <p className="mt-1.5 text-xs text-muted">
                DOCX or PDF, up to 25 MB. Text-based PDFs only.
              </p>
            </div>
          </div>

          <div className="flex shrink-0 flex-col items-start gap-2 sm:items-end">
            <Button
              size="lg"
              onClick={() => inputRef.current?.click()}
              disabled={mutation.isPending}
              className="min-w-36"
            >
              {mutation.isPending ? (
                <Loader2 aria-hidden className="size-4 animate-spin" />
              ) : (
                <Upload aria-hidden className="size-4" />
              )}
              {mutation.isPending
                ? USE_MOCK
                  ? "Uploading…"
                  : "Processing…"
                : "Choose file"}
            </Button>
            <DeviceNote device={device} />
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
        </div>
      </div>

      <p className="flex items-start gap-2 border-t border-line px-4 py-3 text-xs leading-relaxed text-muted sm:hidden">
        <LockKeyhole aria-hidden className="mt-0.5 size-3.5 shrink-0" />
        <span>
          <span className="font-semibold text-ink">Local-first.</span> Contracts
          and decisions stay in this browser. DOCX exports use native tracked
          changes.
        </span>
      </p>

      <div className="hidden gap-px border-t border-line bg-line sm:grid sm:grid-cols-3">
        {TRUST_POINTS.map((point) => {
          const Icon = point.icon;
          return (
            <div
              key={point.title}
              className="flex items-start gap-2.5 bg-panel-muted/70 px-4 py-3 sm:px-5"
            >
              <Icon
                aria-hidden
                className="mt-0.5 size-4 shrink-0 text-accent-ink"
                strokeWidth={1.9}
              />
              <div>
                <p className="text-xs font-semibold text-ink">{point.title}</p>
                <p className="mt-0.5 text-xs leading-relaxed text-muted">
                  {point.body}
                </p>
              </div>
            </div>
          );
        })}
      </div>

      {showProgress ? (
        <div className="border-t border-line bg-panel px-4 py-4 sm:px-5">
          <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
            <p className="flex min-w-0 items-center gap-2 text-sm font-medium text-ink">
              <Loader2
                aria-hidden
                className="size-4 shrink-0 animate-spin text-accent"
              />
              <span aria-live="polite">{analysisStatus(progress)}</span>
            </p>
            <div className="flex items-center gap-3">
              <span
                aria-hidden
                className="text-xs tabular-nums text-muted"
              >
                {percent}% · {plural(elapsedSeconds, "second")}
              </span>
              <Button variant="secondary" size="sm" onClick={cancel}>
                Cancel
              </Button>
            </div>
          </div>
          <Progress
            value={percent}
            max={100}
            label={
              progress?.phase === "download"
                ? "On-device model download progress"
                : "Contract analysis progress"
            }
            className="mt-3 h-1.5"
          />
          <p className="mt-2 text-xs leading-relaxed text-muted">
            {progress?.phase === "download"
              ? "One-time download. The model stays cached in this browser for next time."
              : progress?.onDevice
                ? "Analysis runs on this device. You can cancel and nothing is saved."
                : "You can cancel and nothing is saved."}
          </p>
        </div>
      ) : null}

      {localNotice || error || added ? (
        <div className="space-y-2 border-t border-line bg-panel px-4 py-3 sm:px-5">
          {localNotice ? (
            <p
              role="status"
              className="flex items-start gap-2 rounded-md border border-line bg-panel-muted px-3 py-2 text-xs leading-relaxed text-ink-soft"
            >
              <Info aria-hidden className="mt-0.5 size-3.5 shrink-0" />
              On-device analysis was unavailable ({localNotice}). This result
              came from the server.
            </p>
          ) : null}

          {error ? (
            <p
              role="alert"
              className="flex items-start gap-2 rounded-md border border-risk-critical/25 bg-risk-critical-soft px-3 py-2 text-xs leading-relaxed text-risk-critical"
            >
              <TriangleAlert aria-hidden className="mt-0.5 size-3.5 shrink-0" />
              {error}
            </p>
          ) : null}

          {added ? (
            <p
              role="status"
              className="flex items-start gap-2 rounded-md border border-risk-low/25 bg-risk-low-soft px-3 py-2 text-xs leading-relaxed text-risk-low"
            >
              <CircleCheck aria-hidden className="mt-0.5 size-3.5 shrink-0" />
              {added} added.{" "}
              {USE_MOCK
                ? "A simulated audit is running."
                : "Analyzed and saved in this browser."}
            </p>
          ) : null}
        </div>
      ) : null}

      {USE_MOCK && !added && !error ? (
        <p className="border-t border-line bg-panel-muted/60 px-4 py-2.5 text-[11px] leading-relaxed text-muted sm:px-5">
          Mock mode: uploads are validated locally and audited with fixture
          findings. Set{" "}
          <code className="rounded bg-sunken px-1 py-0.5 font-mono text-[10px]">
            NEXT_PUBLIC_USE_MOCK=false
          </code>{" "}
          to call the Rust API.
        </p>
      ) : null}
    </section>
  );
}

function DeviceNote({ device }: { device: DeviceState }) {
  if (device === "checking") return null;

  const note =
    device === "cached"
      ? {
          icon: Cpu,
          text: "Model cached. Analysis runs on this device.",
          tone: "text-risk-low",
        }
      : device === "ready"
        ? {
            icon: Cpu,
            text: "Runs on this device. First analysis downloads the 650 MB model once.",
            tone: "text-muted",
          }
        : device === "firefox"
          ? {
              icon: TriangleAlert,
              text: "Firefox WebGPU is experimental. Chrome or Edge is more reliable for on-device analysis.",
              tone: "text-risk-medium",
            }
          : {
              icon: TriangleAlert,
              text: "This browser uses the server. Chrome or Edge enables on-device analysis.",
              tone: "text-risk-medium",
            };
  const Icon = note.icon;

  return (
    <p
      className={cn(
        "flex max-w-64 items-start gap-1.5 text-xs leading-relaxed",
        note.tone,
      )}
    >
      <Icon aria-hidden className="mt-0.5 size-3.5 shrink-0" />
      {note.text}
    </p>
  );
}
