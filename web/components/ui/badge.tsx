import { cva, type VariantProps } from "class-variance-authority";
import type { ComponentProps } from "react";

import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium leading-4",
  {
    variants: {
      tone: {
        neutral: "border-line bg-panel-muted text-ink-soft",
        accent: "border-accent/20 bg-accent-soft text-accent-ink",
        success: "border-risk-low/25 bg-risk-low-soft text-risk-low",
        warning: "border-risk-medium/25 bg-risk-medium-soft text-risk-medium",
        danger: "border-risk-critical/25 bg-risk-critical-soft text-risk-critical",
        outline: "border-line-strong bg-transparent text-muted",
      },
    },
    defaultVariants: {
      tone: "neutral",
    },
  },
);

export type BadgeProps = ComponentProps<"span"> &
  VariantProps<typeof badgeVariants>;

export function Badge({ className, tone, ...props }: BadgeProps) {
  return (
    <span className={cn(badgeVariants({ tone }), className)} {...props} />
  );
}

export { badgeVariants };
