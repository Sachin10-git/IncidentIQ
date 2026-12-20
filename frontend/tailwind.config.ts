import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        ink: "var(--color-ink)",
        "ink-hover": "var(--color-ink-hover)",
        slate: "var(--color-deep-slate)",
        "slate-hover": "var(--color-deep-slate-hover)",
        canvas: "var(--color-canvas)",
        surface: "var(--color-surface)",
        border: "var(--color-border)",
        "border-strong": "var(--color-border-strong)",
        muted: "var(--color-muted)",
        "muted-subtle": "var(--color-muted-subtle)",
        overlay: "var(--color-overlay)",
        signal: {
          DEFAULT: "var(--color-signal)",
          hover: "var(--color-signal-hover)",
          subtle: "var(--color-signal-subtle)",
        },
        success: {
          DEFAULT: "var(--color-success)",
          subtle: "var(--color-success-subtle)",
        },
        caution: {
          DEFAULT: "var(--color-caution)",
          subtle: "var(--color-caution-subtle)",
        },
        failure: {
          DEFAULT: "var(--color-failure)",
          hover: "var(--color-failure-hover)",
          subtle: "var(--color-failure-subtle)",
        },
        disabled: "var(--color-disabled)",
      },
      fontFamily: {
        sans: ["var(--font-ibm-plex-sans)", "IBM Plex Sans", "sans-serif"],
        mono: ["var(--font-ibm-plex-mono)", "IBM Plex Mono", "monospace"],
      },
      fontSize: {
        label: ["0.75rem", { lineHeight: "1rem", letterSpacing: "0.01em" }],
        body: ["0.875rem", { lineHeight: "1.375rem" }],
        reading: ["1rem", { lineHeight: "1.625rem" }],
        section: ["1.25rem", { lineHeight: "1.75rem", letterSpacing: "-0.01em" }],
        page: ["1.75rem", { lineHeight: "2.25rem", letterSpacing: "-0.02em" }],
        metric: ["2.25rem", { lineHeight: "2.75rem", letterSpacing: "-0.03em" }],
      },
      spacing: {
        1: "var(--space-1)",
        2: "var(--space-2)",
        3: "var(--space-3)",
        4: "var(--space-4)",
        6: "var(--space-6)",
        8: "var(--space-8)",
        12: "var(--space-12)",
      },
      borderRadius: {
        sm: "var(--radius-sm)",
        DEFAULT: "var(--radius)",
        md: "var(--radius-md)",
        lg: "var(--radius-lg)",
        pill: "var(--radius-pill)",
      },
      borderWidth: {
        DEFAULT: "var(--border-width)",
        2: "var(--border-width-strong)",
      },
      height: {
        control: "var(--control-height)",
        "control-lg": "var(--control-height-lg)",
      },
      maxWidth: {
        content: "var(--content-width)",
        reading: "var(--reading-width)",
      },
      screens: {
        sm: "40rem",
        md: "48rem",
        lg: "64rem",
        xl: "80rem",
        "2xl": "96rem",
      },
      transitionDuration: {
        fast: "var(--motion-fast)",
        standard: "var(--motion-standard)",
      },
      transitionTimingFunction: {
        iiq: "var(--motion-ease)",
      },
    },
  },
  plugins: [],
};

export default config;
