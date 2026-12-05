"use client";

import { useQuery } from "@tanstack/react-query";
import { TriangleAlert } from "lucide-react";

import { getPlaybook } from "@/lib/api";
import { LANGUAGE_LABELS } from "@/lib/types";
import { plural } from "@/lib/utils";

import { RiskBadge } from "./status-badges";
import { Button } from "./ui/button";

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
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Playbook</h1>
          <p className="mt-1 max-w-2xl text-sm leading-relaxed text-muted">
            Every audit runs these versioned positions. A redline replaces a
            whole clause with the fallback; an escalation stays untouched and
            goes to a lawyer.
          </p>
        </div>
        <p
          aria-live="polite"
          className="text-xs text-muted"
        >
          Version {playbook.version} · {playbook.jurisdiction} ·{" "}
          {plural(playbook.rules.length, "rule")}
        </p>
      </header>

      <div className="grid gap-4 xl:grid-cols-2 xl:items-start">
        {playbook.rules.map((rule) => (
          <article
            key={rule.id}
            className="rounded-lg border border-line bg-panel"
          >
            <div className="flex flex-wrap items-start justify-between gap-2 border-b border-line px-4 py-3">
              <div>
                <h2 className="text-sm font-semibold">{rule.title}</h2>
                <p className="mt-0.5 font-mono text-[11px] text-muted">
                  {rule.id} · {rule.issue} ·{" "}
                  {rule.basis.replaceAll("_", " ")}
                </p>
              </div>
              <RiskBadge risk={rule.severity} />
            </div>

            <div className="grid gap-4 px-4 py-3 md:grid-cols-2">
              <div>
                <h3 className="text-[11px] font-medium uppercase tracking-wide text-muted">
                  Requirement
                </h3>
                <p className="mt-1 text-sm leading-relaxed text-ink-soft">
                  {rule.requirement.en}
                </p>
                <details className="mt-2">
                  <summary className="-my-1 inline-flex min-h-6 cursor-pointer items-center py-1 text-xs font-medium text-accent-ink">
                    Hindi requirement
                  </summary>
                  <p
                    lang="hi"
                    className="mt-1 text-sm leading-relaxed text-ink-soft"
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
                <p className="mt-2 text-[11px] leading-relaxed text-muted">
                  Decision risk: accept {rule.risk.accept} · redline{" "}
                  {rule.risk.redline} · escalate {rule.risk.escalate}
                </p>
              </div>
            </div>

            <div className="border-t border-line px-4 py-3">
              <h3 className="text-[11px] font-medium uppercase tracking-wide text-muted">
                Citations
              </h3>
              <ul className="mt-1.5 space-y-1.5">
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
            </div>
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
