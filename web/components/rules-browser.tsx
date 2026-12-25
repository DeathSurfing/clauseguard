"use client";

import { useQuery } from "@tanstack/react-query";
import { ChevronDown, TriangleAlert } from "lucide-react";

import { getPlaybook } from "@/lib/api";
import { LANGUAGE_LABELS, type Risk } from "@/lib/types";
import { plural } from "@/lib/utils";

import { RiskBadge } from "./status-badges";
import { Button } from "./ui/button";

const SEVERITY_STRIPE: Record<Risk, string> = {
  low: "bg-risk-low",
  medium: "bg-risk-medium",
  high: "bg-risk-high",
  critical: "bg-risk-critical",
};

const DISCLOSURE_SUMMARY =
  "flex w-fit min-h-6 cursor-pointer list-none items-center gap-1.5 rounded-sm py-0.5 text-xs font-medium text-accent-ink underline-offset-4 hover:underline [&::-webkit-details-marker]:hidden";

export function RulesBrowser() {
  const query = useQuery({
    queryKey: ["playbook"],
    queryFn: getPlaybook,
  });

  if (query.isLoading) {
    return (
      <div role="status" aria-busy="true" className="space-y-3">
        <span className="sr-only">Loading the playbook…</span>
        {[0, 1, 2].map((row) => (
          <div
            key={row}
            className="h-40 animate-pulse rounded-lg border border-line bg-panel"
          />
        ))}
      </div>
    );
  }

  if (query.isError || !query.data) {
    return (
      <div
        role="alert"
        className="rounded-lg border border-risk-critical/30 bg-panel p-6"
      >
        <p className="flex items-center gap-2 text-sm font-medium text-risk-critical">
          <TriangleAlert aria-hidden className="size-4" />
          Could not load the playbook
        </p>
        <p className="mt-1 text-sm text-muted">
          {query.error instanceof Error
            ? query.error.message
            : "The rules request failed."}
        </p>
        <Button
          size="sm"
          className="mt-3"
          onClick={() => {
            void query.refetch();
          }}
        >
          Try again
        </Button>
      </div>
    );
  }

  const playbook = query.data;

  return (
    <div className="flex flex-col gap-6">
      <header>
        <h1 className="text-[28px] font-semibold leading-tight tracking-[-0.025em] md:text-[32px]">
          Playbook
        </h1>
        <p className="mt-2 max-w-[65ch] text-[15px] leading-6 text-muted">
          Each clause is matched to a type, and only the rules for that type run
          on it. A redline replaces a whole clause with the fallback; an
          escalation stays untouched and goes to a lawyer.
        </p>
        <p
          aria-live="polite"
          className="mt-3 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-muted"
        >
          <span>Version {playbook.version}</span>
          <span aria-hidden="true">·</span>
          <span>{playbook.jurisdiction}</span>
          <span aria-hidden="true">·</span>
          <span>{plural(playbook.rules.length, "rule")}</span>
        </p>
      </header>

      <nav
        aria-label="Rule index"
        className="rounded-lg border border-line bg-panel-muted px-4 py-2.5"
      >
        <h2 className="text-[11px] font-medium uppercase tracking-wide text-muted">
          Rule index
        </h2>
        <ul className="mt-1.5 flex flex-wrap gap-1.5">
          {playbook.rules.map((rule) => (
            <li key={rule.id}>
              <a
                href={`#rule-${rule.id}`}
                className="inline-flex rounded-sm border border-line bg-panel px-2.5 py-1 text-xs leading-4 text-ink-soft underline-offset-4 transition-colors hover:border-line-strong hover:bg-accent-soft hover:text-accent-ink"
              >
                {rule.title}
              </a>
            </li>
          ))}
        </ul>
      </nav>

      <div className="grid gap-4 xl:grid-cols-2 xl:items-start">
        {playbook.rules.map((rule) => (
          <article
            key={rule.id}
            id={`rule-${rule.id}`}
            className="relative scroll-mt-24 overflow-hidden rounded-lg border border-line bg-panel [&:target]:border-line-strong"
          >
            <span
              aria-hidden="true"
              className={`pointer-events-none absolute inset-y-0 left-0 w-[3px] ${SEVERITY_STRIPE[rule.severity]}`}
            />
            <div className="flex flex-wrap items-start justify-between gap-x-3 gap-y-2 border-b border-line px-4 py-3">
              <div className="min-w-0">
                <h2 className="text-[15px] font-semibold leading-6 tracking-[-0.01em]">
                  {rule.title}
                </h2>
                <p className="mt-0.5 flex flex-wrap items-center gap-x-1.5 font-mono text-[11px] leading-4 text-muted">
                  <span>{rule.id}</span>
                  <span aria-hidden="true" className="text-line-strong">
                    /
                  </span>
                  <span>{rule.issue}</span>
                </p>
                {rule.clauseType ? (
                  <p className="mt-1 text-xs leading-4 text-muted">
                    Runs on clause type:{" "}
                    <span className="font-medium text-ink-soft">
                      {rule.clauseType}
                    </span>
                  </p>
                ) : null}
              </div>
              <RiskBadge risk={rule.severity} />
            </div>

            <div className="grid gap-x-5 gap-y-4 px-4 py-3.5 md:grid-cols-2">
              <div>
                <h3 className="text-[11px] font-medium uppercase tracking-wide text-muted">
                  Requirement
                </h3>
                <p className="mt-1 text-sm leading-relaxed text-ink-soft">
                  {rule.requirement.en}
                </p>
                <details className="group mt-2">
                  <summary className={DISCLOSURE_SUMMARY}>
                    <ChevronDown
                      aria-hidden="true"
                      className="size-3.5 shrink-0 transition-transform group-open:rotate-180"
                    />
                    Hindi requirement
                  </summary>
                  <p
                    lang="hi"
                    className="mt-1.5 text-sm leading-relaxed text-ink-soft"
                  >
                    {rule.requirement.hi}
                  </p>
                </details>
              </div>

              <div>
                <h3 className="text-[11px] font-medium uppercase tracking-wide text-muted">
                  Fallback (English)
                </h3>
                <p className="mt-1 font-serif text-sm leading-relaxed text-ink-soft">
                  {rule.fallback.en ?? "Not provided in this language."}
                </p>
                <p className="mt-2 text-xs leading-relaxed text-muted">
                  Decision risk: accept {rule.risk.accept} · redline{" "}
                  {rule.risk.redline} · escalate {rule.risk.escalate}
                </p>
              </div>
            </div>

            <details className="group border-t border-line px-4 py-3">
              <summary className={DISCLOSURE_SUMMARY}>
                <ChevronDown
                  aria-hidden="true"
                  className="size-3.5 shrink-0 transition-transform group-open:rotate-180"
                />
                Citations ({rule.citations.length})
              </summary>
              <ul className="mt-2 space-y-2">
                {rule.citations.map((citation) => (
                  <li
                    key={`${citation.instrument}-${citation.provision}`}
                    className="text-xs leading-relaxed"
                  >
                    <span className="font-medium text-ink">
                      {citation.instrument}
                    </span>
                    <span className="text-ink-soft">
                      , {citation.provision}
                    </span>
                    <span className="block text-muted">{citation.note}</span>
                  </li>
                ))}
              </ul>
            </details>
          </article>
        ))}
      </div>

      <p className="rounded-lg border border-line bg-panel-muted px-4 py-3 text-xs leading-relaxed text-muted">
        {playbook.disclaimer} Supported languages:{" "}
        {playbook.supportedLanguages
          .map((language) => LANGUAGE_LABELS[language])
          .join(", ")}
        .
      </p>
    </div>
  );
}
