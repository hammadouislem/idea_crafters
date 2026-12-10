"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

const NAV = [
  { href: "/", label: "Verdict" },
  { href: "/model", label: "Model" },
  { href: "/retention", label: "Retention" },
  { href: "/economics", label: "Economics" },
  { href: "/segments", label: "Segments" },
  { href: "/actions", label: "Actions" },
  { href: "/tests", label: "Statistical tests" },
];

function ThemeToggle() {
  const [theme, setTheme] = useState<string | null>(null);
  useEffect(() => {
    setTheme(document.documentElement.dataset.theme ?? null);
  }, []);
  const next = () => {
    const isDark =
      theme === "dark" || (theme === null && window.matchMedia("(prefers-color-scheme: dark)").matches);
    const t = isDark ? "light" : "dark";
    document.documentElement.dataset.theme = t;
    try {
      localStorage.setItem("theme", t);
    } catch {}
    setTheme(t);
  };
  return (
    <button
      onClick={next}
      className="rounded-md border border-line px-2.5 py-1 text-xs text-muted hover:text-ink"
      aria-label="Toggle dark mode"
    >
      Theme
    </button>
  );
}

export default function Sidebar() {
  const path = usePathname();
  return (
    <aside className="border-b border-line bg-panel md:sticky md:top-0 md:h-screen md:w-56 md:border-b-0 md:border-r">
      <div className="flex items-center justify-between px-4 py-4 md:block md:px-5 md:py-6">
        <div>
          <div className="text-sm font-semibold tracking-tight">Idea Crafters</div>
          <div className="text-xs text-muted">Tutorios Challenge 2026</div>
        </div>
        <div className="md:mt-4">
          <ThemeToggle />
        </div>
      </div>
      <nav className="flex gap-1 overflow-x-auto px-3 pb-3 md:flex-col md:px-3">
        {NAV.map((n) => {
          const active = n.href === "/" ? path === "/" : path.startsWith(n.href);
          return (
            <Link
              key={n.href}
              href={n.href}
              className={`whitespace-nowrap rounded-md px-3 py-2 text-sm transition-colors ${
                active ? "bg-accent/10 font-medium text-accent" : "text-muted hover:bg-line/50 hover:text-ink"
              }`}
            >
              {n.label}
            </Link>
          );
        })}
      </nav>
    </aside>
  );
}
