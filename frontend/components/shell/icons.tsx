export type ShellIconName = "incidents" | "new" | "evidence" | "evaluation" | "menu" | "close";

export function ShellIcon({
  name,
  className = "h-5 w-5",
}: {
  name: ShellIconName;
  className?: string;
}) {
  const common = {
    "aria-hidden": true as const,
    className,
    fill: "none",
    stroke: "currentColor",
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    strokeWidth: 1.8,
    viewBox: "0 0 24 24",
  };

  switch (name) {
    case "incidents":
      return (
        <svg {...common}>
          <path d="M12 3.5 21 19H3l9-15.5Z" />
          <path d="M12 9v4.5M12 17h.01" />
        </svg>
      );
    case "new":
      return (
        <svg {...common}>
          <circle cx="12" cy="12" r="9" />
          <path d="M12 8v8M8 12h8" />
        </svg>
      );
    case "evidence":
      return (
        <svg {...common}>
          <path d="M8 3.5h7l4 4V20a1 1 0 0 1-1 1H8a1 1 0 0 1-1-1V4.5a1 1 0 0 1 1-1Z" />
          <path d="M15 3.5v5h4M10 12h6M10 16h6M4 7v13a1 1 0 0 0 1 1" />
        </svg>
      );
    case "evaluation":
      return (
        <svg {...common}>
          <path d="M4 19.5h16M6.5 16V11M12 16V6.5M17.5 16v-3.5" />
          <path d="m5 8 5-3 5 4 4-3" />
        </svg>
      );
    case "menu":
      return (
        <svg {...common}>
          <path d="M4 7h16M4 12h16M4 17h16" />
        </svg>
      );
    case "close":
      return (
        <svg {...common}>
          <path d="m6 6 12 12M18 6 6 18" />
        </svg>
      );
  }
}

export function BrandMark() {
  return (
    <svg
      aria-hidden="true"
      className="h-9 w-9 shrink-0"
      fill="none"
      viewBox="0 0 36 36"
    >
      <rect x="1" y="1" width="34" height="34" rx="8" fill="#087E8B" />
      <path
        d="M8 19h5l2.5-6 4.5 12 2.5-6H28"
        stroke="white"
        strokeLinecap="round"
        strokeLinejoin="round"
        strokeWidth="2"
      />
    </svg>
  );
}
