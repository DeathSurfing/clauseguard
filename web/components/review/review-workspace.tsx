"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowLeft,
  Download,
  FileText,
  Loader2,
  Lock,
  TriangleAlert,
} from "lucide-react";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";

import { getFindings, patchFinding, resolveConflict } from "@/lib/api";
import {
  hasUnresolvedConflict,
  matchesFilter,
  primaryEscalation,
  primaryOpenFinding,
  REVIEW_FILTERS,
  summarizeReview,
  withResolvedConflict,
  withUpdatedFinding,
  type ReviewFilter,
} from "@/lib/review";
import {
  LANGUAGE_LABELS,
  type ClauseGroup,
  type Finding,
  type FindingPatch,
  type FindingStatus,
  type ReviewPayload,
} from "@/lib/types";
import { cn, plural } from "@/lib/utils";

import { Button } from "../ui/button";
import { AuditProgress } from "./audit-progress";
import { ClauseCard } from "./clause-card";
import { ClauseOutline } from "./clause-outline";
import { ExportDialog } from "./export-dialog";
import { FindingPanel } from "./finding-panel";
import { PaneSwitcher, type PaneItem } from "./pane-switcher";
import { PdfPreview } from "./pdf-preview";

type MobileTab = "outline" | "clause" | "findings";

export function ReviewWorkspace({ documentId }: { documentId: string }) {
  const queryClient = useQueryClient();
  const queryKey = useMemo(
    () => ["review", documentId] as const,
    [documentId],
  );
  const query = useQuery({
    queryKey,
    queryFn: () => getFindings(documentId),
    refetchInterval: (current) =>
      current.state.data?.document.status === "auditing" ? 1200 : false,
  });

  const payload = query.data;
  const [filter, setFilter] = useState<ReviewFilter>("all");
  const [selectedClauseId, setSelectedClauseId] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [mobileTab, setMobileTab] = useState<MobileTab>("clause");
  const [exportOpen, setExportOpen] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const [errorAnnouncement, setErrorAnnouncement] = useState("");
  const [pendingPane, setPendingPane] = useState<MobileTab | null>(null);
  const outlinePaneRef = useRef<HTMLElement>(null);
  const clausePaneRef = useRef<HTMLElement>(null);
  const findingsPaneRef = useRef<HTMLElement>(null);

  const groups = payload?.groups ?? [];
  const visibleGroups = useMemo(
    () => groups.filter((group) => matchesFilter(group, filter)),
    [groups, filter],
  );
  const activeGroup =
    visibleGroups.find((group) => group.clause.id === selectedClauseId) ??
    visibleGroups[0] ??
    null;
  const summary = useMemo(
    () => (payload ? summarizeReview(payload) : null),
    [payload],
  );

  useEffect(() => {
    if (visibleGroups.length === 0) return;
    if (
      !visibleGroups.some((group) => group.clause.id === selectedClauseId)
    ) {
      setSelectedClauseId(visibleGroups[0]?.clause.id ?? null);
    }
  }, [visibleGroups, selectedClauseId]);

  useEffect(() => {
    setEditingId(null);
  }, [selectedClauseId]);

  // Moving between panes by action (open findings, pick a clause) hides the
  // control that was focused, so put focus on the pane the user asked for.
  useEffect(() => {
    if (!pendingPane) return;
    const target =
      pendingPane === "outline"
        ? outlinePaneRef
        : pendingPane === "clause"
          ? clausePaneRef
          : findingsPaneRef;
    target.current?.focus();
    setPendingPane(null);
  }, [pendingPane, mobileTab, activeGroup?.clause.id]);

  const patchMutation = useMutation({
    mutationFn: ({
      findingId,
      patch,
    }: {
      findingId: string;
      patch: FindingPatch;
    }) => patchFinding(documentId, findingId, patch),
    onMutate: async ({ findingId, patch }) => {
      await queryClient.cancelQueries({ queryKey });
      const previous = queryClient.getQueryData<ReviewPayload>(queryKey);
      if (previous) {
        queryClient.setQueryData<ReviewPayload>(
          queryKey,
          withUpdatedFinding(previous, findingId, patch),
        );
      }
      return { previous };
    },
    onError: (error, _variables, context) => {
      if (context?.previous) {
        queryClient.setQueryData(queryKey, context.previous);
      }
      setErrorAnnouncement(
        error instanceof Error
          ? error.message
          : "The decision could not be saved. Try again.",
      );
    },
    onSuccess: (finding) => {
      setErrorAnnouncement("");
      queryClient.setQueryData<ReviewPayload>(queryKey, (previous) =>
        previous
          ? withUpdatedFinding(previous, finding.id, {
              status: finding.status,
              editedReplacement: finding.editedReplacement,
            })
          : previous,
      );
      const clause = payload?.groups.find(
        (group) => group.clause.id === finding.clauseId,
      )?.clause.ordinal;
      const where = clause ? ` on clause ${clause}` : "";
      if (finding.status === "accepted") {
        setAnnouncement(`Accepted ${finding.ruleTitle}${where}.`);
      } else if (finding.status === "edited") {
        setAnnouncement(
          `Edited replacement for ${finding.ruleTitle}${where}, saved as accepted.`,
        );
      } else if (finding.status === "rejected") {
        setAnnouncement(`Rejected ${finding.ruleTitle}${where}.`);
      } else if (finding.status === "acknowledged") {
        setAnnouncement(
          `Acknowledged escalation for ${finding.ruleTitle}${where}.`,
        );
      } else {
        setAnnouncement(`Reopened ${finding.ruleTitle}${where}.`);
      }
    },
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey });
    },
  });

  const resolveMutation = useMutation({
    mutationFn: ({
      clauseId,
      findingId,
    }: {
      clauseId: string;
      findingId: string;
    }) => resolveConflict(documentId, clauseId, findingId),
    onMutate: async ({ clauseId, findingId }) => {
      await queryClient.cancelQueries({ queryKey });
      const previous = queryClient.getQueryData<ReviewPayload>(queryKey);
      if (previous) {
        queryClient.setQueryData<ReviewPayload>(
          queryKey,
          withResolvedConflict(previous, clauseId, findingId),
        );
      }
      return { previous };
    },
    onError: (error, _variables, context) => {
      if (context?.previous) {
        queryClient.setQueryData(queryKey, context.previous);
      }
      setErrorAnnouncement(
        error instanceof Error
          ? error.message
          : "The conflict could not be resolved. Try again.",
      );
    },
    onSuccess: (next) => {
      setErrorAnnouncement("");
      queryClient.setQueryData<ReviewPayload>(queryKey, next);
      setAnnouncement(
        "Conflict resolved: one replacement accepted, the other rejected.",
      );
      // The apply button unmounts with the conflict footer; land focus on the
      // findings pane instead of letting it fall back to the document body.
      setPendingPane("findings");
    },
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey });
    },
  });

  const pending = patchMutation.isPending || resolveMutation.isPending;
  const mutatePatch = patchMutation.mutate;

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.defaultPrevented ||
        event.isComposing ||
        event.metaKey ||
        event.ctrlKey ||
        event.altKey ||
        event.shiftKey
      ) {
        return;
      }
      const target = event.target;
      if (
        target instanceof HTMLElement &&
        target.closest(
          "input, textarea, select, [contenteditable='true'], [role='dialog'], a, button, summary, [role='button'], [role='link'], [role='tab']",
        )
      ) {
        return;
      }
      if (exportOpen || document.querySelector("dialog[open]")) return;

      const key = event.key.toLowerCase();

      if (key === "j" || key === "k") {
        if (!activeGroup) return;
        const index = visibleGroups.findIndex(
          (group) => group.clause.id === activeGroup.clause.id,
        );
        if (index === -1) return;
        const nextIndex =
          key === "j"
            ? Math.min(visibleGroups.length - 1, index + 1)
            : Math.max(0, index - 1);
        const next = visibleGroups[nextIndex];
        if (next && next.clause.id !== activeGroup.clause.id) {
          event.preventDefault();
          setSelectedClauseId(next.clause.id);
          setAnnouncement(
            `Clause ${next.clause.ordinal}: ${
              next.clause.title ?? `Clause ${next.clause.ordinal}`
            }.`,
          );
        }
        return;
      }

      if (!activeGroup || editingId || event.repeat) return;

      const openFinding = primaryOpenFinding(activeGroup);
      if (key === "a") {
        if (
          openFinding &&
          openFinding.decision !== "escalate" &&
          !hasUnresolvedConflict(activeGroup) &&
          !pending
        ) {
          event.preventDefault();
          mutatePatch({
            findingId: openFinding.id,
            patch: { status: "accepted" },
          });
        }
      } else if (key === "r") {
        if (openFinding && !pending) {
          event.preventDefault();
          mutatePatch({
            findingId: openFinding.id,
            patch: { status: "rejected" },
          });
        }
      } else if (key === "e") {
        if (openFinding?.decision === "redline" && !pending) {
          event.preventDefault();
          setEditingId(openFinding.id);
        }
      } else if (key === "x") {
        const escalation = primaryEscalation(activeGroup);
        if (escalation && !pending) {
          event.preventDefault();
          mutatePatch({
            findingId: escalation.id,
            patch: { status: "acknowledged" },
          });
        }
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    activeGroup,
    visibleGroups,
    editingId,
    exportOpen,
    pending,
    mutatePatch,
  ]);

  if (query.isLoading) {
    return (
      <div
        role="status"
        className="flex flex-1 items-center justify-center gap-2 py-24 text-sm text-muted"
      >
        <h1 className="sr-only">Loading review</h1>
        <Loader2 aria-hidden className="size-4 animate-spin" />
        Loading review workspace…
      </div>
    );
  }

  if (query.isError || !payload || !summary) {
    return (
      <div
        role="alert"
        className="mx-auto mt-10 w-full max-w-xl rounded-lg border border-risk-critical/30 bg-panel p-6"
      >
        <h1 className="sr-only">Review unavailable</h1>
        <p className="flex items-center gap-2 text-sm font-medium text-risk-critical">
          <TriangleAlert aria-hidden className="size-4" />
          Could not open this document
        </p>
        <p className="mt-1 text-sm text-muted">
          {query.error instanceof Error
            ? query.error.message
            : "The document is not available."}
        </p>
        <div className="mt-4 flex gap-2">
          <Button
            size="sm"
            onClick={() => {
              void query.refetch();
            }}
          >
            Try again
          </Button>
          <Link
            href="/"
            className="inline-flex h-7 items-center rounded-md px-2.5 text-xs font-medium text-ink-soft hover:bg-sunken"
          >
            Back to documents
          </Link>
        </div>
      </div>
    );
  }

  const selectClause = (clauseId: string, nextTab: MobileTab = "clause") => {
    const group = groups.find((item) => item.clause.id === clauseId);
    setSelectedClauseId(clauseId);
    setEditingId(null);
    setMobileTab(nextTab);
    setPendingPane(nextTab);
    if (group) {
      setAnnouncement(
        `Clause ${group.clause.ordinal}: ${
          group.clause.title ?? `Clause ${group.clause.ordinal}`
        }.`,
      );
    }
  };

  const changeFilter = (next: ReviewFilter) => {
    setFilter(next);
    const count = groups.filter((group) => matchesFilter(group, next)).length;
    const label =
      REVIEW_FILTERS.find((item) => item.value === next)?.label ?? next;
    setAnnouncement(
      next === "all"
        ? `Showing all ${plural(count, "clause")}.`
        : `${plural(count, "clause")} ${count === 1 ? "matches" : "match"} ${label}.`,
    );
  };

  const applyStatus = (
    finding: Finding,
    status: FindingStatus,
    editedReplacement?: string,
  ) => {
    patchMutation.mutate({
      findingId: finding.id,
      patch: { status, editedReplacement },
    });
  };

  const saveEdit = (finding: Finding, text: string) => {
    patchMutation.mutate(
      {
        findingId: finding.id,
        patch: { status: "edited", editedReplacement: text },
      },
      { onSuccess: () => setEditingId(null) },
    );
  };

  const acceptAll = async (group: ClauseGroup) => {
    if (hasUnresolvedConflict(group)) return;
    const open = group.findings.filter(
      (finding) => finding.status === "open",
    );
    try {
      for (const finding of open) {
        await patchMutation.mutateAsync({
          findingId: finding.id,
          patch: {
            status:
              finding.decision === "escalate" ? "acknowledged" : "accepted",
          },
        });
      }
      setAnnouncement(
        open.length > 0
          ? `Accepted ${plural(open.length, "finding")} on clause ${group.clause.ordinal}.`
          : "No open findings on this clause.",
      );
      // Accept all disables itself once nothing is open, which would drop
      // focus to the body. Keep the user in the findings pane.
      setPendingPane("findings");
    } catch {
      // patchMutation.onError already announced the failure and rolled back.
    }
  };

  const paneItems: PaneItem<MobileTab>[] = [
    { value: "outline", label: "Outline", count: visibleGroups.length },
    { value: "clause", label: "Clause" },
    {
      value: "findings",
      label: "Findings",
      count: activeGroup?.findings.length,
    },
  ];

  if (payload.document.status !== "ready") {
    return (
      <div className="flex flex-col gap-4">
        <h1 className="sr-only">{payload.document.filename}</h1>
        <Link
          href="/"
          className="inline-flex min-h-6 w-fit items-center gap-1 rounded-sm px-1 text-xs font-medium text-muted hover:text-ink"
        >
          <ArrowLeft aria-hidden className="size-3.5" />
          All documents
        </Link>
        <AuditProgress payload={payload} />
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-4">
      <p
        role="status"
        aria-live="polite"
        aria-atomic="true"
        className="sr-only"
      >
        {announcement}
      </p>
      <p role="alert" className="sr-only">
        {errorAnnouncement}
      </p>

      <header className="flex flex-col gap-3">
        <Link
          href="/"
          className="inline-flex min-h-6 w-fit items-center gap-1 rounded-sm px-1 text-xs font-medium text-muted hover:text-ink"
        >
          <ArrowLeft aria-hidden className="size-3.5" />
          All documents
        </Link>

        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h1 className="flex items-center gap-2 text-xl font-semibold tracking-tight">
              <FileText aria-hidden className="size-5 shrink-0 text-muted" />
              <span className="truncate">{payload.document.filename}</span>
            </h1>
            <p className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted">
              <span>{LANGUAGE_LABELS[payload.document.language]}</span>
              <span aria-hidden>·</span>
              <span>
                {payload.model === "laya-rl-agent"
                  ? "Laya base"
                  : payload.model === "fake-inference"
                    ? "Fake model"
                    : payload.model}
              </span>
              <span aria-hidden>·</span>
              <span>Playbook v{payload.playbook.version}</span>
              <span aria-hidden>·</span>
              <span>{plural(summary.clauseCount, "clause")}</span>
              <span aria-hidden>·</span>
              <span>{summary.openCount} open</span>
              <span aria-hidden>·</span>
              <span>{summary.acceptedRedlines} accepted redlines</span>
              {summary.editedCount > 0 ? (
                <>
                  <span aria-hidden>·</span>
                  <span>{summary.editedCount} edited</span>
                </>
              ) : null}
            </p>
          </div>

          <div className="flex flex-col items-end gap-1">
            <Button
              variant="primary"
              onClick={() => setExportOpen(true)}
              disabled={summary.conflictCount > 0}
              aria-describedby={
                summary.conflictCount > 0 ? "export-blocked" : undefined
              }
            >
              <Download aria-hidden className="size-4" />
              Export redline
            </Button>
            <p className="text-[11px] text-muted">
              {payload.document.kind === "pdf"
                ? "PDF with highlighted redlines"
                : "DOCX with native tracked changes"}
            </p>
          </div>
        </div>

        {summary.conflictCount > 0 ? (
          <p
            id="export-blocked"
            className="flex items-start gap-1.5 rounded-md border border-risk-high/30 bg-risk-high-soft px-3 py-2 text-xs leading-relaxed text-risk-high"
          >
            <Lock aria-hidden className="mt-0.5 size-3.5 shrink-0" />
            <span>
              <strong>Export blocked.</strong> Resolve{" "}
              {plural(summary.conflictCount, "clause conflict")} below. Each
              conflicted clause needs one chosen replacement.
            </span>
          </p>
        ) : null}
      </header>

      <div className="xl:hidden">
        <PaneSwitcher
          label="Review panes"
          items={paneItems}
          value={mobileTab}
          onChange={setMobileTab}
          idPrefix="review-panel"
        />
      </div>

      <div className="grid gap-4 xl:grid-cols-[248px_minmax(0,1fr)_400px] xl:items-start">
        <section
          ref={outlinePaneRef}
          id="review-panel-outline"
          aria-label="Clause outline"
          tabIndex={-1}
          className={cn(
            "outline-none focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-accent",
            mobileTab !== "outline" && "hidden xl:block",
          )}
        >
          <ClauseOutline
            groups={visibleGroups}
            activeClauseId={activeGroup?.clause.id ?? null}
            filter={filter}
            onFilterChange={changeFilter}
            onSelect={(clauseId) => selectClause(clauseId)}
          />
        </section>

        <section
          ref={clausePaneRef}
          id="review-panel-clause"
          aria-label={
            activeGroup
              ? `Clause ${activeGroup.clause.ordinal}: ${
                  activeGroup.clause.title ?? "Untitled"
                }`
              : "Clause text"
          }
          tabIndex={-1}
          className={cn(
            "outline-none focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-accent",
            mobileTab !== "clause" && "hidden xl:block",
          )}
        >
          {payload.document.kind === "pdf" ? (
            <PdfPreview documentId={payload.document.id} />
          ) : null}
          {activeGroup ? (
            <ClauseCard
              group={activeGroup}
              onOpenFindings={() => {
                setMobileTab("findings");
                setPendingPane("findings");
              }}
            />
          ) : (
            <div className="rounded-lg border border-line bg-panel p-6 text-sm text-muted">
              No clause matches this filter. Switch the filter to All to keep
              reviewing.
            </div>
          )}
        </section>

        <section
          ref={findingsPaneRef}
          id="review-panel-findings"
          aria-label={
            activeGroup
              ? `Findings for clause ${activeGroup.clause.ordinal}`
              : "Findings"
          }
          tabIndex={-1}
          className={cn(
            "outline-none focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-accent",
            mobileTab !== "findings" && "hidden xl:block",
          )}
        >
          <FindingPanel
            group={activeGroup}
            rules={payload.rules}
            pending={pending}
            editingId={editingId}
            onStatus={applyStatus}
            onEdit={setEditingId}
            onSaveEdit={saveEdit}
            onResolve={(clauseId, findingId) =>
              resolveMutation.mutate({ clauseId, findingId })
            }
            onAcceptAll={(group) => {
              void acceptAll(group);
            }}
          />
        </section>
      </div>

      <ExportDialog
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        payload={payload}
        summary={summary}
        onSelectClause={(clauseId) => {
          setFilter("all");
          selectClause(clauseId, "findings");
        }}
      />
    </div>
  );
}
