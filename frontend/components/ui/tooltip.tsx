"use client";

import { cloneElement, useId, type ReactElement } from "react";

export function Tooltip({
  content,
  children,
}: {
  content: string;
  children: ReactElement<{ "aria-describedby"?: string }>;
}) {
  const tooltipId = useId();
  const describedBy = children.props["aria-describedby"];

  return (
    <span className="group relative inline-flex">
      {cloneElement(children, {
        "aria-describedby": [describedBy, tooltipId].filter(Boolean).join(" "),
      })}
      <span
        id={tooltipId}
        role="tooltip"
        className="pointer-events-none invisible absolute bottom-full left-1/2 z-20 mb-2 w-max max-w-56 -translate-x-1/2 rounded bg-ink px-2.5 py-1.5 text-label font-medium text-white opacity-0 shadow-md transition-opacity duration-fast group-hover:visible group-hover:opacity-100 group-focus-within:visible group-focus-within:opacity-100"
      >
        {content}
      </span>
    </span>
  );
}
