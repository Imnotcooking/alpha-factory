"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { Icon } from "@/components/icons";
import { disclosure } from "@/lib/operations-replay";

const routes = [
  { href: "/", label: "Home", icon: "home" },
  { href: "/analysis", label: "Analysis", icon: "chart" },
  { href: "/plan", label: "Plans", icon: "layers" },
] as const;
export function Workspace({ children }: { children: ReactNode }) {
  const pathname = usePathname().replace(/\/$/, "") || "/";
  const current = routes.find((route) => route.href === pathname) ?? routes[0];
  const links = routes.map(({ href, label, icon }) =>
    <Link key={href} href={href} aria-current={href === pathname ? "page" : undefined}
      className={href === pathname ? "active" : ""}>
      <Icon name={icon} /><span>{label}</span>
    </Link>,
  );
  return (
      <div className="app-shell">
        <a className="skip-link" href="#main-content">Skip to content</a>
        <aside className="sidebar">
          <Link className="brand" href="/" aria-label="Alpha Factory Operations Home">
            <span className="brand-mark">OQ</span>
            <span className="brand-copy"><strong>Alpha Factory</strong><small>Operations</small></span>
          </Link>
          <nav className="sidebar-navigation" aria-label="Operations navigation">{links}</nav>
          <div className="sidebar-safety"><Icon name="shield" /><div><strong>Trading off</strong><span>{disclosure}</span></div></div>
        </aside>
        <div className="workspace">
          <header className="topbar">
            <div className="topbar-title"><span className="breadcrumb">Operations</span><h1>{current.label}</h1></div>
          </header>
          <main id="main-content" tabIndex={-1}>{children}</main>
        </div>
        <nav className="mobile-navigation" aria-label="Operations mobile navigation">{links}</nav>
      </div>
  );
}
