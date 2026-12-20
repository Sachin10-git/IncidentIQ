import { useId, type HTMLAttributes, type ReactNode } from "react";
import { SpinnerMark } from "./button";

export type StatusTone = "neutral" | "active" | "success" | "caution" | "failure";

const statusClasses: Record<StatusTone, string> = {
  neutral: "border-border bg-canvas text-muted",
  active: "border-signal-subtle bg-signal-subtle text-signal-hover",
  success: "border-success-subtle bg-success-subtle text-success",
  caution: "border-caution-subtle bg-caution-subtle text-caution",
  failure: "border-failure-subtle bg-failure-subtle text-failure",
};

const dotClasses: Record<StatusTone, string> = {
  neutral: "bg-muted-subtle",
  active: "bg-signal",
  success: "bg-success",
  caution: "bg-caution",
  failure: "bg-failure",
};

export interface StatusBadgeProps extends HTMLAttributes<HTMLSpanElement> {
  tone?: StatusTone;
  children: ReactNode;
}

export function StatusBadge({
  tone = "neutral",
  className = "",
  children,
  ...props
}: StatusBadgeProps) {
  return (
    <span
      {...props}
      className={`inline-flex min-h-6 items-center gap-1.5 rounded-pill border px-2.5 py-0.5 text-label font-semibold ${statusClasses[tone]} ${className}`}
    >
      <span aria-hidden="true" className={`h-1.5 w-1.5 rounded-pill ${dotClasses[tone]}`} />
      {children}
    </span>
  );
}

export function LoadingIndicator({
  label = "Loading",
  className = "",
}: {
  label?: string;
  className?: string;
}) {
  return (
    <div role="status" className={`inline-flex items-center gap-2 text-body text-muted ${className}`}>
      <SpinnerMark />
      <span>{label}</span>
    </div>
  );
}

export interface SkeletonProps extends HTMLAttributes<HTMLDivElement> {
  shape?: "line" | "block" | "circle";
}

export function Skeleton({ shape = "line", className = "", ...props }: SkeletonProps) {
  const shapeClass = {
    line: "h-4 w-full rounded-sm",
    block: "min-h-24 w-full rounded-md",
    circle: "h-10 w-10 rounded-pill",
  }[shape];

  return (
    <div
      {...props}
      aria-hidden="true"
      className={`animate-pulse bg-border ${shapeClass} ${className}`}
    />
  );
}

export function EmptyState({
  title,
  description,
  action,
  className = "",
}: {
  title: string;
  description: string;
  action?: ReactNode;
  className?: string;
}) {
  const titleId = useId();

  return (
    <section
      aria-labelledby={titleId}
      className={`grid justify-items-start gap-2 border-l-2 border-border-strong py-2 pl-4 ${className}`}
    >
      <h2 id={titleId} className="text-section font-semibold text-ink">
        {title}
      </h2>
      <p className="max-w-reading text-body text-muted">{description}</p>
      {action ? <div className="pt-2">{action}</div> : null}
    </section>
  );
}

export function ErrorState({
  title = "Something went wrong",
  description,
  action,
  className = "",
}: {
  title?: string;
  description: string;
  action?: ReactNode;
  className?: string;
}) {
  const titleId = useId();

  return (
    <section
      role="alert"
      aria-labelledby={titleId}
      className={`grid justify-items-start gap-2 rounded-md border border-failure-subtle bg-failure-subtle p-4 ${className}`}
    >
      <h2 id={titleId} className="text-section font-semibold text-failure">
        {title}
      </h2>
      <p className="max-w-reading text-body text-ink">{description}</p>
      {action ? <div className="pt-2">{action}</div> : null}
    </section>
  );
}
