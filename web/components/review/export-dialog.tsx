"use client";

import { Download, Lock } from "lucide-react";
import { useEffect, useId, useState } from "react";

import { documentExportUrl, USE_MOCK } from "@/lib/api";
import { hasUnresolvedConflict, type ReviewSummary } from "@/lib/review";
import type { ReviewPayload } from "@/lib/types";
import { cn, plural } from "@/lib/utils";

import { Button, buttonVariants } from "../ui/button";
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

export function ExportDialog({
  open,
  onClose,
  payload,
  summary,
  onSelectClause,
}: ExportDialogProps) {
  const [acknowledged, setAcknowledged] = useState(false);
  const disclaimerId = useId();
  const blocked = summary.conflictCount > 0;
  const conflicts = payload.groups.filter(hasUnresolvedConflict);
  const ready = acknowledged && !blocked && !USE_MOCK;

  useEffect(() => {
    if (!open) setAcknowledged(false);
  }, [open]);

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
          {ready ? (
            <a
              href={documentExportUrl(payload.document.id)}
              className={buttonVariants({ variant: "primary" })}
            >
              <Download aria-hidden className="size-4" />
              Download .docx
            </a>
          ) : (
            <Button
              variant="primary"
              disabled
              title={
                USE_MOCK
                  ? "Mock mode has no binary export."
                  : blocked
                    ? "Resolve the conflicts first."
                    : "Accept the disclaimer first."
              }
            >
              <Download aria-hidden className="size-4" />
              Download .docx
            </Button>
          )}
        </>
      }
    >
      <div className="flex flex-col gap-4">
        <dl className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <Stat label="Accepted redlines" value={summary.acceptedRedlines} />
          <Stat label="Edited" value={summary.editedCount} />
          <Stat label="Escalations" value={summary.escalateCount} />
          <Stat
            label="Unresolved conflicts"
            value={summary.conflictCount}
            danger
          />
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
            <ul className="mt-2 flex flex-wrap gap-1">
              {conflicts.map((group) => (
                <li key={group.clause.id}>
                  <button
                    type="button"
                    onClick={() => {
                      onSelectClause(group.clause.id);
                      onClose();
                    }}
                    className="rounded-sm border border-risk-critical/30 bg-panel px-2 py-1 text-[11px] font-medium text-risk-critical hover:bg-risk-critical-soft"
                  >
                    Clause {group.clause.ordinal}
                    {group.clause.title ? `: ${group.clause.title}` : ""}
                  </button>
                </li>
              ))}
            </ul>
          </div>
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
            className="mt-0.5 size-3.5"
          />
          <span>
            I understand this is a review aid, not legal advice. A qualified
            lawyer must review the export before it is sent to a counterparty.
          </span>
        </label>

        <p className="text-[11px] leading-relaxed text-muted">
          The DOCX marks accepted redlines as native tracked changes authored
          by ClauseGuard. Escalated clauses stay unedited and appear in the
          export summary.
        </p>

        {USE_MOCK ? (
          <p className="rounded-md border border-line bg-panel-muted px-3 py-2 text-[11px] leading-relaxed text-muted">
            Mock mode: the download button is disabled because no Rust backend
            is running. Decisions still persist in this browser session.
          </p>
        ) : null}
      </div>
    </Dialog>
  );
}
