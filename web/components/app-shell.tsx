import Link from "next/link";
import { Scale } from "lucide-react";
import type { ReactNode } from "react";

import { NavLinks } from "./nav-links";
import { RouteFocus } from "./route-focus";

export function AppShell({ children }: { children: ReactNode }) {
  return (
    <>
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-4 focus:z-50 focus:rounded-md focus:border focus:border-line-strong focus:bg-panel focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-accent-ink focus:shadow-lg"
      >
        Skip to main content
      </a>
      <RouteFocus />
      <header className="sticky top-0 z-30 border-b border-line bg-panel/95 backdrop-blur supports-[backdrop-filter]:bg-panel/85">
        <div className="mx-auto flex min-h-15 w-full max-w-[1600px] flex-wrap items-center gap-x-3 gap-y-1 px-4 py-2 sm:h-15 sm:flex-nowrap sm:gap-6 sm:py-0 lg:px-8">
          <Link
            href="/"
            className="flex items-center gap-2.5 rounded-md"
            aria-label="ClauseGuard home"
          >
            <span className="grid size-8 place-items-center rounded-md bg-accent text-white shadow-[inset_0_1px_0_rgb(255_255_255/0.14)]">
              <Scale aria-hidden className="size-4.5" strokeWidth={2} />
            </span>
            <span className="text-[15px] font-semibold tracking-[-0.01em]">
              ClauseGuard
            </span>
          </Link>
          <NavLinks />
          <p className="ml-auto hidden text-xs text-muted sm:block">
            Review aid, not legal advice.
          </p>
        </div>
      </header>

      <main
        id="main-content"
        aria-label="Main content"
        tabIndex={-1}
        className="mx-auto flex w-full max-w-[1600px] flex-1 flex-col px-4 py-6 outline-none lg:px-8 lg:py-8"
      >
        {children}
      </main>

      <footer className="border-t border-line bg-panel">
        <div className="mx-auto flex w-full max-w-[1600px] flex-col gap-1 px-4 py-4 text-xs leading-relaxed text-muted lg:flex-row lg:items-center lg:justify-between lg:gap-6 lg:px-8">
          <p>
            ClauseGuard. Contract review against a versioned legal playbook.
          </p>
          <p>
            Findings are machine suggestions. A qualified lawyer makes the
            final call.
          </p>
        </div>
      </footer>
    </>
  );
}
