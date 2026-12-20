import type { ButtonHTMLAttributes, ReactNode } from "react";

export type ButtonVariant = "primary" | "secondary" | "subtle" | "destructive";

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  loading?: boolean;
  loadingLabel?: string;
  children: ReactNode;
}

const variantClasses: Record<ButtonVariant, string> = {
  primary:
    "border-signal bg-signal text-white hover:border-signal-hover hover:bg-signal-hover active:translate-y-px",
  secondary:
    "border-border-strong bg-surface text-ink hover:border-muted hover:bg-canvas active:translate-y-px",
  subtle:
    "border-transparent bg-transparent text-ink hover:border-border hover:bg-canvas active:translate-y-px",
  destructive:
    "border-failure bg-failure text-white hover:border-failure-hover hover:bg-failure-hover active:translate-y-px",
};

function SpinnerMark({ small = false }: { small?: boolean }) {
  return (
    <span
      aria-hidden="true"
      className={`inline-block animate-spin rounded-pill border-2 border-current border-r-transparent ${small ? "h-3.5 w-3.5" : "h-4 w-4"}`}
    />
  );
}

export function Button({
  variant = "primary",
  loading = false,
  loadingLabel = "Working",
  disabled,
  type = "button",
  className = "",
  children,
  ...props
}: ButtonProps) {
  const inactive = disabled || loading;

  return (
    <button
      {...props}
      type={type}
      disabled={inactive}
      aria-busy={loading || undefined}
      className={`iiq-interactive inline-flex min-h-control items-center justify-center gap-2 rounded border px-4 py-2 text-body font-semibold shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal focus-visible:ring-offset-2 disabled:translate-y-0 disabled:cursor-not-allowed disabled:border-border disabled:bg-disabled disabled:text-muted-subtle disabled:shadow-none ${variantClasses[variant]} ${className}`}
    >
      {loading ? <SpinnerMark small /> : null}
      <span>{children}</span>
      {loading ? <span className="sr-only">{loadingLabel}</span> : null}
    </button>
  );
}

export { SpinnerMark };
