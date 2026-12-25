"use client";

import { Download, Loader2, Lock } from "lucide-react";
import { useEffect, useId, useState } from "react";

import { exportDocument, USE_MOCK } from "@/lib/api";
import {
  hasUncertainType,
  hasUnresolvedConflict,
  type ReviewSummary,
} from "@/lib/review";
import type { ClauseGroup, DocumentKind, ReviewPayload } from "@/lib/types";
import { cn, plural } from "@/lib/utils";

import { Button } from "../ui/button";
import { Dialog } from "../ui/dialog";

interface ExportDialogProps {
  open: boolean;
  onClose: () => void;
  payload: ReviewPayload;
  summary: ReviewSummary;
  onSelectClause: (clauseId: string) => void;
}

function Stat({
  label,
  value,
  danger,
}: {
  label: string;
  value: number;
  danger?: boolean;
}) {
  return (
    <div className="rounded-md border border-line bg-panel-muted px-3 py-2">
      <dt className="text-[11px] text-muted">{label}</dt>
      <dd
        className={cn(
          "mt-0.5 text-lg font-semibold tabular-nums",
          danger && value > 0 ? "text-risk-critical" : "text-ink",
        )}
      >
        {value}
      </dd>
    </div>
  );
}

function ClauseLinks({
  groups,
  ordinalOffset,
  onOpen,
  className,
}: {
  groups: ClauseGroup[];
  ordinalOffset: number;
  onOpen: (clauseId: string) => void;
  className: string;
}) {
  return (
    <ul className="mt-2 flex flex-wrap gap-1">
      {groups.map((group) => (
        <li key={group.clause.id}>
          <button
            type="button"
            onClick={() => onOpen(group.clause.id)}
            className={cn(
              "inline-flex min-h-6 items-center rounded-sm border bg-panel px-2.5 py-1 text-[11px] font-medium",
              className,
            )}
          >
            Clause {group.clause.ordinal + ordinalOffset}
            {group.clause.title ? `: ${group.clause.title}` : ""}
          </button>
        </li>
      ))}
    </ul>
  );
}

function redlineFilename(filename: string, kind: DocumentKind): string {
  const extension = kind === "pdf" ? ".pdf" : ".docx";
  const stem = filename.toLowerCase().endsWith(extension)
    ? filename.slice(0, -extension.length)
    : filename;
  return `${stem}-redline${extension}`;
}

function exportDisabledReason({
  mock,
  blocked,
  hasRedline,
  acknowledged,
}: {
  mock: boolean;
  blocked: boolean;
  hasRedline: boolean;
  acknowledged: boolean;
}): string | undefined {
  if (mock) return "Mock mode has no binary export.";
  if (blocked) return "Resolve the conflicts first.";
  if (!hasRedline) return "Accept or edit at least one redline first.";
  if (!acknowledged) return "Accept the disclaimer first.";
  return undefined;
}

export function ExportDialog({
  open,
  onClose,
  payload,
  summary,
  onSelectClause,
}: ExportDialogProps) {
  const [acknowledged, setAcknowledged] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const disclaimerId = useId();
  const reasonId = useId();
  const kind = payload.document.kind;
  const blocked = summary.conflictCount > 0;
  const hasRedline = summary.acceptedRedlines > 0;
  const conflicts = payload.groups.filter(hasUnresolvedConflict);
  const uncertain = payload.groups.filter(hasUncertainType);
  const ordinalOffset = payload.groups[0]?.clause.ordinal === 0 ? 1 : 0;

  const disabledReason = exportDisabledReason({
    mock: USE_MOCK,
    blocked,
    hasRedline,
    acknowledged,
  });
  const ready = disabledReason === undefined;

  useEffect(() => {
    if (!open) {
      setAcknowledged(false);
      setError(null);
    }
  }, [open]);

  const openClause = (clauseId: string) => {
    onSelectClause(clauseId);
    onClose();
  };

  const download = async () => {
    setExporting(true);
    setError(null);
    try {
      const blob = await exportDocument(payload.document.id);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = redlineFilename(payload.document.filename, kind);
      anchor.click();
      anchor.remove();
      setTimeout(() => URL.revokeObjectURL(url), 0);
    } catch (exportError) {
      setError(
        exportError instanceof Error
          ? exportError.message
          : "The export failed. Try again.",
      );
    } finally {
      setExporting(false);
    }
  };

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Export redline"
      description={`${payload.document.filename} · playbook v${payload.playbook.version}`}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="primary"
            disabled={!ready || exporting}
            aria-describedby={disabledReason ? reasonId : undefined}
            onClick={() => {
              void download();
            }}
            title={disabledReason}
          >
            {exporting ? (
              <Loader2 aria-hidden className="size-4 animate-spin" />
            ) : (
              <Download aria-hidden className="size-4" />
            )}
            {exporting
              ? "Exporting…"
              : kind === "pdf"
                ? "Download .pdf"
                : "Download .docx"}
          </Button>
        </>
      }
    >
      <div className="flex flex-col gap-4">
        <p id={reasonId} className="sr-only">
          {disabledReason ?? "Ready to export."}
        </p>
        <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3">
          <Stat label="Accepted redlines" value={summary.acceptedRedlines} />
          <Stat label="Edited" value={summary.editedCount} />
          <Stat label="Escalations" value={summary.escalateCount} />
          <Stat
            label="Unresolved conflicts"
            value={summary.conflictCount}
            danger
          />
          <Stat label="Uncertain clause type" value={summary.uncertainCount} />
          <Stat label="Not covered" value={summary.notCoveredCount} />
        </dl>

        {blocked ? (
          <div
            role="alert"
            className="rounded-md border border-risk-critical/30 bg-risk-critical-soft px-3 py-2.5 text-xs leading-relaxed text-risk-critical"
          >
            <p className="flex items-center gap-1.5 font-medium">
              <Lock aria-hidden className="size-3.5" />
              Export blocked
            </p>
            <p className="mt-1">
              Resolve {plural(summary.conflictCount, "clause conflict")} before
              exporting. Open a conflicted clause to choose its replacement.
            </p>
            <ClauseLinks
              groups={conflicts}
              ordinalOffset={ordinalOffset}
              onOpen={openClause}
              className="border-risk-critical/30 text-risk-critical hover:bg-risk-critical-soft"
            />
          </div>
        ) : null}

        {uncertain.length > 0 ? (
          <div className="rounded-md border border-risk-medium/30 bg-risk-medium-soft px-3 py-2.5 text-xs leading-relaxed text-risk-medium">
            <p className="font-medium">
              {plural(uncertain.length, "clause")} of uncertain type
            </p>
            <p className="mt-1">
              ClauseGuard could not tell what{" "}
              {uncertain.length === 1 ? "this clause is" : "these clauses are"}{" "}
              about. A lawyer must read{" "}
              {uncertain.length === 1 ? "it" : "them"} before signature.
            </p>
            <ClauseLinks
              groups={uncertain}
              ordinalOffset={ordinalOffset}
              onOpen={openClause}
              className="border-risk-medium/30 text-risk-medium hover:bg-risk-medium-soft"
            />
          </div>
        ) : null}

        {summary.notCoveredCount > 0 ? (
          <p className="rounded-md border border-line bg-panel-muted px-3 py-2 text-xs leading-relaxed text-muted">
            {plural(summary.notCoveredCount, "clause")} not covered by the
            playbook. No rule was run on{" "}
            {summary.notCoveredCount === 1 ? "it" : "them"}, which is not an
            acceptance.
          </p>
        ) : null}

        {!blocked && !hasRedline && !USE_MOCK ? (
          <p className="rounded-md border border-line bg-panel-muted px-3 py-2 text-xs leading-relaxed text-muted">
            Accept or edit at least one redline to enable the export.
          </p>
        ) : null}

        <label
          htmlFor={disclaimerId}
          className="flex items-start gap-2 rounded-md border border-line bg-panel-muted px-3 py-2.5 text-xs leading-relaxed text-ink-soft"
        >
          <input
            id={disclaimerId}
            type="checkbox"
            checked={acknowledged}
            onChange={(event) => setAcknowledged(event.target.checked)}
            className="mt-0.5 size-4 accent-accent"
          />
          <span>
            I understand this is a review aid, not legal advice. A qualified
            lawyer must review the export before it is sent to a counterparty.
          </span>
        </label>

        <p className="text-xs leading-relaxed text-muted">
          {kind === "pdf"
            ? "The PDF highlights accepted redlines on the original pages without rewriting their text. Every other clause stays unmarked."
            : "The DOCX marks accepted redlines as native tracked changes authored by ClauseGuard. Every other clause stays unedited."}
        </p>

        {error ? (
          <p
            role="alert"
            className="rounded-md border border-risk-critical/30 bg-risk-critical-soft px-3 py-2 text-xs leading-relaxed text-risk-critical"
          >
            {error}
          </p>
        ) : null}

        {USE_MOCK ? (
          <p className="rounded-md border border-line bg-panel-muted px-3 py-2 text-xs leading-relaxed text-muted">
            Mock mode: the download button is disabled because no Rust backend
            is running. Decisions still persist in this browser session.
          </p>
        ) : null}
      </div>
    </Dialog>
  );
}
