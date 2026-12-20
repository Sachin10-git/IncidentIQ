import { StatusBadge } from "@/components/ui";

export function FeaturePlaceholder({
  title,
  description,
}: {
  title: string;
  description: string;
}) {
  return (
    <section aria-labelledby="feature-title" className="max-w-reading py-6 sm:py-10">
      <StatusBadge tone="neutral">Not implemented</StatusBadge>
      <h1 id="feature-title" className="mt-4 text-page font-semibold tracking-tight text-ink">
        {title}
      </h1>
      <p className="mt-3 text-reading text-muted">{description}</p>
      <p className="mt-6 border-l-2 border-border-strong pl-4 text-body text-muted">
        This destination is present for navigation planning. Its product functionality is part of
        a later frontend stage.
      </p>
    </section>
  );
}
