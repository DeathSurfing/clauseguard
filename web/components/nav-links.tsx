"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { cn } from "@/lib/utils";

const LINKS = [
  {
    href: "/",
    label: "Documents",
    isActive: (path: string) =>
      path === "/" || path.startsWith("/documents"),
  },
  {
    href: "/rules",
    label: "Playbook",
    isActive: (path: string) => path.startsWith("/rules"),
  },
];

export function NavLinks() {
  const pathname = usePathname();
  return (
    <nav aria-label="Primary" className="flex items-center gap-1">
      {LINKS.map((link) => {
        const active = link.isActive(pathname);
        return (
          <Link
            key={link.href}
            href={link.href}
            aria-current={active ? "page" : undefined}
            className={cn(
              "inline-flex min-h-9 items-center rounded-sm px-2.5 py-1.5 text-sm transition-colors",
              active
                ? "bg-accent-soft font-medium text-accent-ink"
                : "text-ink-soft hover:bg-panel-muted hover:text-ink",
            )}
          >
            {link.label}
          </Link>
        );
      })}
    </nav>
  );
}
