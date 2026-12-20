"use client";

import { useEffect, useState } from "react";
import { fetchApiHealth, type ApiHealthState } from "@/lib/api/health";
import { StatusBadge, type StatusTone } from "@/components/ui";

const healthPresentation: Record<
  ApiHealthState,
  { label: string; tone: StatusTone }
> = {
  loading: { label: "Checking API", tone: "neutral" },
  healthy: { label: "API process healthy", tone: "success" },
  unavailable: { label: "API unavailable", tone: "failure" },
  error: { label: "Health check error", tone: "caution" },
};

export function ApiHealthIndicator() {
  const [health, setHealth] = useState<ApiHealthState>("loading");

  useEffect(() => {
    let active = true;
    let controller: AbortController | undefined;

    const checkHealth = async () => {
      controller?.abort();
      const requestController = new AbortController();
      controller = requestController;
      try {
        const nextHealth = await fetchApiHealth(requestController.signal);
        if (active) setHealth(nextHealth);
      } catch {
        if (active && !requestController.signal.aborted) setHealth("error");
      }
    };

    void checkHealth();
    const interval = window.setInterval(() => void checkHealth(), 30_000);
    return () => {
      active = false;
      window.clearInterval(interval);
      controller?.abort();
    };
  }, []);

  const presentation = healthPresentation[health];

  return (
    <div
      aria-live="polite"
      aria-label={`IncidentIQ API process: ${presentation.label}`}
      className="flex items-center"
    >
      <StatusBadge tone={presentation.tone} title="Reports API/process health only">
        {presentation.label}
      </StatusBadge>
    </div>
  );
}
