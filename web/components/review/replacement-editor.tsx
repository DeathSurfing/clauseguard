"use client";

import { useState } from "react";

import type { Finding } from "@/lib/types";

import { Button } from "../ui/button";
import { Textarea } from "../ui/textarea";

const MAX_CLAUSE_CHARS = 12_000;

interface ReplacementEditorProps {
  finding: Finding;
  pending: boolean;
  onSave: (text: string) => void;
  onCancel: () => void;
}

export function ReplacementEditor({
  finding,
  pending,
  onSave,
  onCancel,
}: ReplacementEditorProps) {
  const fallback = finding.replacement ?? "";
  const [value, setValue] = useState(finding.editedReplacement ?? fallback);
  const changed = value !== (finding.editedReplacement ?? fallback);
  const tooLong = value.length > MAX_CLAUSE_CHARS;

  return (
    <div className="mt-3 rounded-md border border-accent/30 bg-accent-soft/40 p-3">
      <label
        htmlFor={`replacement-${finding.id}`}
        className="text-xs font-medium text-ink"
      >
        Edit replacement
      </label>
      <p className="mt-0.5 text-[11px] leading-relaxed text-muted">
        The whole clause is replaced. Saving marks this finding edited and
        counts it as accepted.
      </p>
      <Textarea
        id={`replacement-${finding.id}`}
        value={value}
        rows={6}
        autoFocus
        aria-describedby={`replacement-count-${finding.id}`}
        aria-invalid={tooLong}
        onChange={(event) => setValue(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            event.preventDefault();
            onCancel();
          }
        }}
        className="mt-2"
      />
      <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
        <p
          id={`replacement-count-${finding.id}`}
          className="text-[11px] text-muted"
        >
          {value.length.toLocaleString()} characters
          {changed ? " · unsaved changes" : ""}
        </p>
        <div className="flex flex-wrap gap-1.5">
          <Button
            size="sm"
            variant="ghost"
            onClick={() => setValue(fallback)}
            disabled={value === fallback || pending}
          >
            Reset to fallback
          </Button>
          <Button size="sm" variant="ghost" onClick={onCancel}>
            Cancel
          </Button>
          <Button
            size="sm"
            variant="primary"
            onClick={() => onSave(value)}
            disabled={pending || tooLong || value.trim().length === 0}
          >
            {pending ? "Saving…" : "Save as accepted"}
          </Button>
        </div>
      </div>
      {tooLong ? (
        <p role="alert" className="mt-1.5 text-[11px] text-risk-critical">
          The clause limit is {MAX_CLAUSE_CHARS.toLocaleString()} characters.
          Shorten the replacement before saving.
        </p>
      ) : null}
    </div>
  );
}
