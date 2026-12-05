import type { ComponentProps } from "react";

import { cn } from "@/lib/utils";

export function Textarea({ className, ...props }: ComponentProps<"textarea">) {
  return (
    <textarea
      className={cn(
        "block w-full resize-y rounded-md border border-line-strong bg-panel px-3 py-2 font-serif text-sm leading-relaxed text-ink placeholder:text-muted",
        className,
      )}
      {...props}
    />
  );
}
