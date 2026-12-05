import Link from "next/link";
import { Scale } from "lucide-react";
import type { ReactNode } from "react";

import { NavLinks } from "./nav-links";

export function AppShell({ children }: { children: ReactNode }) {
  return (
    <>
      <header className="sticky top-0 z-30 border-b border-line bg-panel/95 backdrop-blur">
        <div className="mx-auto flex h-14 w-full max-w-[1600px] items-center gap-6 px-4 lg:px-6">
          <Link
            href="/"
            className="flex items-center gap-2.5 rounded-sm"
            aria-label="ClauseGuard home"
          >
            <span className="grid size-7 place-items-center rounded-sm bg-accent text-white">
              <Scale aria-hidden className="size-4" strokeWidth={2.2} />
            </span>
            <span className="text-[15px] font-semibold tracking-tight">
              ClauseGuard
            </span>
          </Link>
          <NavLinks />
          <p className="ml-auto hidden text-xs text-muted sm:block">
            Review aid, not legal advice.
          </p>
        </div>
      </header>

      <main className="mx-auto flex w-full max-w-[1600px] flex-1 flex-col px-4 py-6 lg:px-6">
        {children}
      </main>

      <footer className="border-t border-line bg-panel">
        <div className="mx-auto flex w-full max-w-[1600px] flex-col gap-1 px-4 py-4 text-xs text-muted lg:flex-row lg:items-center lg:justify-between lg:px-6">
          <p>
            ClauseGuard playbook review. Findings are machine suggestions; a
            qualified lawyer makes the final call.
          </p>
          <p>Nothing is applied without explicit review.</p>
        </div>
      </footer>
    </>
  );
}
