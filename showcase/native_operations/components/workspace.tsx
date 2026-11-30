"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { Icon } from "@/components/icons";
import { disclosure, instruments } from "@/lib/operations-replay";
import styles from "./workspace.module.css";

const groups = [
  { href: "/", label: "Home", short: "Home", icon: "home" },
  { href: "/analysis", label: "Analysis", short: "Analysis", icon: "chart", children: [
    { href: "/analysis/holdings", label: "Holdings & Performance" },
    { href: "/analysis/risk", label: "Portfolio Risk" },
    { href: "/analysis/equity", label: "Equity Research" },
  ] },
  { href: "/plan", label: "Plans & Goals", short: "Plans", icon: "layers" },
  { href: "/learn", label: "Learn", short: "Learn", icon: "document", children: [
    { href: "/learn/journal", label: "Portfolio Journal" },
  ] },
] as const;

export function Workspace({ children }: { children: ReactNode }) {
  const pathname = usePathname().replace(/\/$/, "") || "/";
  const inSection = (href: string) => pathname === href || (href !== "/" && pathname.startsWith(href + "/"));
  const routes = groups.flatMap(group => [
    {href:group.href as string,label:group.label as string},
    ...("children" in group ? group.children : []),
  ]);
  const current = routes.find(route => route.href === pathname)?.label
    ?? (pathname.endsWith("/NVDA") ? "NVIDIA" : pathname === "/calendar" ? "Calendar & Activity" : instruments[pathname.split("/").at(-1)!]?.name)
    ?? "Portfolio Operations";
  const groupLink = ({href, label, short, icon}: typeof groups[number], mobile = false) => (
    <Link key={href} href={href} aria-current={pathname === href ? "page" : undefined}
      className={inSection(href) ? "active" : ""}>
      <Icon name={icon}/><span>{mobile ? short : label}</span>
    </Link>
  );
  return <div className="app-shell">
    <a className="skip-link" href="#main-content">Skip to content</a>
    <aside className="sidebar">
      <Link className="brand" href="/" aria-label="Alpha Factory Portfolio Operations Home">
        <span className="brand-mark">AF</span><span className="brand-copy"><strong>Alpha Factory</strong><small>Portfolio Operations</small></span>
      </Link>
      <nav className="sidebar-navigation" aria-label="Operations navigation">
        {groups.map(group => <div key={group.href}>{groupLink(group)}
          {"children" in group && inSection(group.href) && <div className={styles.nested}>{group.children.map(route =>
            <Link key={route.href} href={route.href} aria-current={pathname === route.href ? "page" : undefined}
              className={inSection(route.href) ? "active" : ""}>{route.label}</Link>)}</div>}
        </div>)}
        <Link href="/calendar" aria-current={pathname === "/calendar" ? "page" : undefined}
          className={pathname === "/calendar" ? "active" : ""}><Icon name="pulse" />Calendar &amp; Activity</Link>
      </nav>
      <div className="sidebar-safety"><Icon name="shield"/><div><strong>{pathname.endsWith("/NVDA") ? "Public company reference" : "Historical simulation"}</strong>
        <span>{pathname.endsWith("/NVDA") ? "Reported SEC filing data" : disclosure}</span></div></div>
    </aside>
    <div className="workspace">
      <header className="topbar">
        <div className="topbar-title"><span className="breadcrumb">Portfolio Operations</span><h1>{current}</h1></div>
      </header>
      <main id="main-content" tabIndex={-1}>{children}</main>
    </div>
    <nav className={`mobile-navigation ${styles.mobile}`} aria-label="Operations mobile navigation">{groups.map(group => groupLink(group,true))}</nav>
  </div>;
}
