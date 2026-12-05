"use client";

import { usePathname } from "next/navigation";
import { useEffect, useRef } from "react";

/**
 * Client-side route changes do not move focus the way a full page load does.
 * After the first render, put focus back on the main landmark so keyboard and
 * screen-reader users start each page at its content, not at the top nav.
 */
export function RouteFocus() {
  const pathname = usePathname();
  const previousPathname = useRef(pathname);

  useEffect(() => {
    if (previousPathname.current === pathname) return;
    previousPathname.current = pathname;
    document.getElementById("main-content")?.focus();
  }, [pathname]);

  return null;
}
