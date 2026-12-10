import type { ReactNode } from "react";

export function PageHeader({ eyebrow, title, children }: { eyebrow: string; title: string; children?: ReactNode }) {
  return (
    <header className="mb-8">
      <div className="text-xs font-semibold uppercase tracking-wider text-accent">{eyebrow}</div>
      <h1 className="mt-1 text-2xl font-semibold tracking-tight md:text-3xl">{title}</h1>
      {children && <div className="mt-3 max-w-3xl text-sm leading-relaxed text-muted">{children}</div>}
    </header>
  );
}

export function Card({ title, children, className = "" }: { title?: string; children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-xl border border-line bg-panel p-5 ${className}`}>
      {title && <h2 className="mb-4 text-sm font-semibold">{title}</h2>}
      {children}
    </section>
  );
}

export function Kpi({ label, value, sub, tone = "ink" }: { label: string; value: string; sub?: string; tone?: "ink" | "bad" | "good" | "accent" }) {
  const color = { ink: "text-ink", bad: "text-bad", good: "text-good", accent: "text-accent" }[tone];
  return (
    <div className="rounded-xl border border-line bg-panel p-5">
      <div className="text-xs text-muted">{label}</div>
      <div className={`mt-2 text-3xl font-semibold tabular-nums tracking-tight ${color}`}>{value}</div>
      {sub && <div className="mt-1 text-xs text-muted">{sub}</div>}
    </div>
  );
}

export function Badge({ ok, yes = "viable", no = "not viable" }: { ok: boolean; yes?: string; no?: string }) {
  return (
    <span
      className={`inline-flex rounded-full px-2 py-0.5 text-xs font-medium ${
        ok ? "bg-good/15 text-good" : "bg-bad/15 text-bad"
      }`}
    >
      {ok ? yes : no}
    </span>
  );
}

export const fmt = {
  pct: (x: number, d = 0) => `${(x * 100).toFixed(d)}%`,
  dzd: (x: number) => `${Math.round(x).toLocaleString("en-US")} DZD`,
  num: (x: number, d = 2) => x.toFixed(d),
  x: (x: number) => `${x.toFixed(2)}×`,
};
