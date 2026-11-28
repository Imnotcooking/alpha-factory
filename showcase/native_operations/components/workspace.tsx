"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { createContext, useContext, useState, type ReactNode } from "react";
import { Icon } from "@/components/icons";
import { GlassPanel, MetricCard, SectionHeading, StatusBadge } from "@/components/primitives";
import { NavChart } from "@/components/nav-chart";
import { formatMoney } from "@/lib/i18n";
import replay from "@/lib/synthetic-replay.json";

const routes = [
  { href: "/", label: "Home", icon: "home" },
  { href: "/analysis", label: "Analysis", icon: "chart" },
  { href: "/plan", label: "Plans", icon: "layers" },
] as const;
const ReplayContext = createContext({ cursor: 0, advance: () => {}, reset: () => {} });
const money = (value: number) => formatMoney(value, "USD", "en", { maximumFractionDigits: 2, minimumFractionDigits: 2 });

export function Workspace({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const [cursor, setCursor] = useState(0);
  const current = routes.find((route) => route.href === pathname) ?? routes[0];
  const links = routes.map(({ href, label, icon }) =>
    <Link key={href} href={href} aria-current={href === pathname ? "page" : undefined}
      className={href === pathname ? "active" : ""}>
      <Icon name={icon} /><span>{label}</span>
    </Link>,
  );
  return (
    <ReplayContext.Provider value={{
      cursor, advance: () => setCursor((index) => Math.min(index + 1, replay.sessions.length - 1)),
      reset: () => setCursor(0),
    }}>
      <div className="app-shell">
        <a className="skip-link" href="#main-content">Skip to content</a>
        <aside className="sidebar">
          <Link className="brand" href="/" aria-label="Alpha Factory Operations Home">
            <span className="brand-mark">OQ</span>
            <span className="brand-copy"><strong>Alpha Factory</strong><small>Operations</small></span>
          </Link>
          <nav className="sidebar-navigation" aria-label="Operations navigation">{links}</nav>
          <div className="sidebar-safety"><Icon name="shield" /><div><strong>Trading off</strong><span>{replay.disclosure}</span></div></div>
        </aside>
        <div className="workspace">
          <header className="topbar">
            <div className="topbar-title"><span className="breadcrumb">Operations</span><h1>{current.label}</h1></div>
            <div className="topbar-actions"><StatusBadge tone="info">Simulated data</StatusBadge></div>
          </header>
          <main id="main-content" tabIndex={-1}>{children}</main>
        </div>
        <nav className="mobile-navigation" aria-label="Operations mobile navigation">{links}</nav>
      </div>
    </ReplayContext.Provider>
  );
}

export function Operations({ section }: { section: "home" | "analysis" | "plan" }) {
  const { cursor, advance, reset } = useContext(ReplayContext);
  const { nav, positions, plan } = replay.sessions[cursor];
  const points = [...replay.history, ...replay.sessions.slice(0, cursor + 1).map((session) => session.nav)];

  return <>
    <SectionHeading eyebrow={replay.disclosure} title="SIM-ACCOUNT-01"
      description={`Historical replay · ${nav.date}`}
      aside={<>
        <button className="primary-button" onClick={advance} disabled={cursor === replay.sessions.length - 1}>Advance one session</button>
        <button className="secondary-button" onClick={reset}>Reset demo</button>
      </>} />
    {section !== "plan" && <>
      <div className="metrics-grid">
        <MetricCard label="Portfolio NAV" value={money(nav.net_liquidation)} />
        <MetricCard label="Cash" value={money(nav.cash)} />
        <MetricCard label="Daily P&L" value={money(nav.daily_pnl ?? 0)} />
      </div>
      <GlassPanel>
        <SectionHeading title="Portfolio history" />
        <NavChart points={points} label="Portfolio NAV" description="Simulated NAV and drawdown"
          locale="en" accountScopeId="SIM-ACCOUNT-01" reportingHistory replayNow={Date.parse(nav.as_of)} />
      </GlassPanel>
    </>}
    {section === "analysis" && <GlassPanel>
      <SectionHeading title="Holdings" />
      <div className="table-scroll"><table>
        <thead><tr><th>Fictional instrument</th><th>Shares</th><th>Market value</th></tr></thead>
        <tbody>{positions.map((position) => <tr key={position.symbol}>
          <td>{position.symbol}</td><td>{position.shares}</td><td>{money(position.value)}</td>
        </tr>)}</tbody>
      </table></div>
    </GlassPanel>}
    {section !== "analysis" && <GlassPanel>
      <SectionHeading title="Plan monitoring" description={`${plan.symbol} · ${plan.filled} of ${plan.target} shares simulated-filled`} />
      <p>{plan.reason}</p>
      <p>Research evidence · {plan.evidence}</p>
      {process.env.NEXT_PUBLIC_ADMISSIONS_RESEARCH_URL && <a
        href={`${process.env.NEXT_PUBLIC_ADMISSIONS_RESEARCH_URL.replace(/\/$/, "")}/Results?record=${encodeURIComponent(plan.factor)}`}>
        Open matching Research evidence
      </a>}
      <div className="table-scroll"><table>
        <thead><tr><th>Shares</th><th>Limit</th><th>Status</th></tr></thead>
        <tbody>{plan.levels.map((level) => <tr key={level.limit}>
          <td>{level.shares}</td><td>{money(level.limit)}</td><td><StatusBadge>{level.status}</StatusBadge></td>
        </tr>)}</tbody>
      </table></div>
    </GlassPanel>}
  </>;
}
