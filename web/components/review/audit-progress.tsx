"use client";

import { useQuery } from "@tanstack/react-query";
import { CircleX, Loader2 } from "lucide-react";

import { getJob } from "@/lib/api";
import { LANGUAGE_LABELS, type AuditJob, type ReviewPayload } from "@/lib/types";

import { Card, CardBody } from "../ui/card";
import { Progress } from "../ui/progress";

function rulesLabel(job: AuditJob | null): string {
  if (!job) return "playbook queued";
  return job.rules.length > 0 ? `${job.rules.length} rules` : "playbook";
}

export function AuditProgress({ payload }: { payload: ReviewPayload }) {
  const { document } = payload;
  const jobId = payload.job?.id;
  const jobQuery = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => getJob(jobId ?? ""),
    enabled: Boolean(jobId),
    refetchInterval: 800,
  });
  const job = jobQuery.data ?? payload.job;
  const failed = document.status === "failed";
  const title = failed
    ? "Processing failed"
    : document.status === "extracting"
      ? "Extracting clauses"
      : "Audit running";

  return (
    <Card className="mx-auto w-full max-w-2xl">
      <CardBody className="flex flex-col gap-4 py-6">
        <div className="flex items-start gap-3">
          <span
            className={
              failed
                ? "grid size-9 shrink-0 place-items-center rounded-md bg-risk-critical-soft text-risk-critical"
                : "grid size-9 shrink-0 place-items-center rounded-md bg-accent-soft text-accent-ink"
            }
          >
            {failed ? (
              <CircleX aria-hidden className="size-5" />
            ) : (
              <Loader2 aria-hidden className="size-5 animate-spin" />
            )}
          </span>
          <div>
            <h2 className="text-sm font-semibold">{title}</h2>
            <p className="mt-0.5 text-xs text-muted">
              {document.filename} · {LANGUAGE_LABELS[document.language]} ·
              playbook v{document.playbookVersion}
            </p>
          </div>
        </div>

        {failed ? (
          <div
            role="alert"
            className="rounded-md border border-risk-critical/30 bg-risk-critical-soft px-3 py-2 text-xs leading-relaxed text-risk-critical"
          >
            <p className="font-medium">{document.errorCode ?? "Processing failed"}</p>
            <p className="mt-0.5">
              {document.errorMessage ??
                "The document could not be processed. Try another file."}
            </p>
          </div>
        ) : (
          <>
            <Progress
              value={job?.doneSteps ?? 0}
              max={job?.totalSteps ?? 1}
              label="Audit progress"
            />
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
              <p aria-live="polite">
                {job
                  ? `${job.doneSteps.toLocaleString()} of ${job.totalSteps.toLocaleString()} clause-rule checks`
                  : "Waiting for the audit job to start…"}
              </p>
              <p>
                {document.clauseCount} clauses · {rulesLabel(job)}
              </p>
            </div>
          </>
        )}

        <p className="text-[11px] leading-relaxed text-muted">
          This view refreshes automatically. You can leave this page and come
          back; the audit keeps running.
        </p>
      </CardBody>
    </Card>
  );
}
