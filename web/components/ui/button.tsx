import { cva, type VariantProps } from "class-variance-authority";
import type { ComponentProps } from "react";

import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-md text-sm font-medium transition-colors disabled:pointer-events-none disabled:opacity-45",
  {
    variants: {
      variant: {
        primary:
          "bg-accent text-white hover:bg-accent-ink disabled:hover:bg-accent",
        secondary:
          "border border-line-strong bg-panel text-ink hover:bg-panel-muted",
        ghost: "text-ink-soft hover:bg-sunken hover:text-ink",
        danger:
          "border border-risk-critical/25 bg-risk-critical-soft text-risk-critical hover:bg-risk-critical/10",
        link: "text-accent-ink underline decoration-accent/30 underline-offset-2 hover:decoration-accent",
      },
      size: {
        sm: "h-7 px-2.5 text-xs",
        md: "h-9 px-3.5",
        lg: "h-10 px-4",
        icon: "size-9",
      },
    },
    defaultVariants: {
      variant: "secondary",
      size: "md",
    },
  },
);

export type ButtonProps = ComponentProps<"button"> &
  VariantProps<typeof buttonVariants>;

export function Button({
  className,
  variant,
  size,
  type = "button",
  ...props
}: ButtonProps) {
  return (
    <button
      type={type}
      className={cn(buttonVariants({ variant, size }), className)}
      {...props}
    />
  );
}

export { buttonVariants };
