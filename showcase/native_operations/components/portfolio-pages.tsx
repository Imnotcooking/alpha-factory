"use client";
import Link from "next/link";
import { useState } from "react";
import { GlassPanel, MetricCard, SectionHeading } from "./primitives";
import { useReplay } from "@/lib/replay-session";
import { holdings, instruments, market } from "@/lib/operations-replay";
import { activity, eur, number, percent, performance, risk, usd } from "@/lib/analytics";
import styles from "./portfolio-pages.module.css";

export const routes = {
  holdings: "/analysis/holdings", risk: "/analysis/risk", equity: "/analysis/equity",
  journal: "/learn/journal", calendar: "/calendar",
};
export const companyUrl = (symbol: string) => `${routes.equity}/${symbol}`;
export function Table({ children }: { children: React.ReactNode }) {
  return <div className="table-scroll" tabIndex={0} aria-label="Scrollable data table"><table className={styles.table}>{children}</table></div>;
}
export function PageSection({ title, detail, back = "/analysis", children }: {
  title: string; detail?: string; back?: string; children: React.ReactNode;
}) {
  return <div className={styles.stack}>
    <Link className={styles.inlineLink} href={back}>← {back === "/analysis" ? "Analysis" : back === routes.equity ? "Equity Research" : "Home"}</Link>
    <GlassPanel><SectionHeading eyebrow="Simulated data" title={title} description={detail} />{children}</GlassPanel>
  </div>;
}

function MatchedChart({ data }: { data: ReturnType<typeof performance>["points"] }) {
  const [selected, setSelected] = useState<string>();
  const active = data.find((point) => point.date === selected) ?? data.at(-1)!;
  const vals = data.flatMap((point) => [point.portfolio, point.benchmark]);
  const low = Math.min(...vals) - 1, high = Math.max(...vals) + 1;
  const x = (index: number) => 37 + index * 533 / (data.length - 1);
  const y = (value: number) => 148 - 135 * (value - low) / (high - low);
  return <figure className={styles.figure}>
    <svg viewBox="0 0 590 170" role="img" aria-label="Simulated portfolio and benchmark indexed to 100">
      {[low, (low + high) / 2, high].map((value) => <g key={value}><line x1="37" x2="570" y1={y(value)} y2={y(value)} stroke="currentColor" opacity=".2"/><text x="2" y={y(value) + 4}>{value.toFixed(0)}</text></g>)}
      {(["portfolio", "benchmark"] as const).map((key) => <polyline key={key} fill="none" vectorEffect="non-scaling-stroke" strokeWidth="2"
        stroke={key === "portfolio" ? "var(--accent-mint)" : "var(--accent-blue)"}
        points={data.map((row, i) => `${x(i)},${y(row[key])}`).join(" ")} />)}
      <line x1={x(data.indexOf(active))} x2={x(data.indexOf(active))} y1="12" y2="149" stroke="currentColor" strokeDasharray="3 4"/>
    </svg>
    <figcaption className={styles.controls}><label>Observation <select value={active.date} onChange={(event) => setSelected(event.target.value)}>
      {data.map((point) => <option key={point.date}>{point.date}</option>)}
    </select></label><span>Portfolio <strong>{active.portfolio.toFixed(2)}</strong></span><span>Benchmark <strong>{active.benchmark.toFixed(2)}</strong></span></figcaption>
  </figure>;
}

export function AnalysisOverview() {
  const state = useReplay();
  const stats = performance(state);
  const options = [
    [routes.holdings, "Holdings & Performance", usd(state.points.at(-1)!.net_liquidation * 100), "Positions, cost, P&L and matched benchmark"],
    [routes.risk, "Portfolio Risk", percent(stats.volatility), "Annualized volatility, beta, correlation and allocation estimates"],
    [routes.equity, "Equity Research", String(state.positions.length), "Held issuers, watchlist and 12–1 momentum candidates"],
  ];
  return <div className={styles.stack}>
    <SectionHeading eyebrow="Fictional portfolio" title="Analysis overview" description="The same replay snapshot powers holdings, risk and issuer research." />
    <div className={styles.cards}>{options.map(([href, title, value, detail]) => <Link key={href} className={styles.card} href={href}>
      <strong>{title} →</strong><b>{value}</b><span>{detail}</span>
    </Link>)}</div>
  </div>;
}

export function HoldingsPage() {
  const state = useReplay();
  const [unit, setUnit] = useState<"weight" | "eur">("weight");
  const [ascending, setAscending] = useState(false);
  const [period, setPeriod] = useState("all");
  const nav = Math.round(state.points.at(-1)!.net_liquidation * 100);
  const stats = performance(state, period === "60" ? 60 : undefined);
  const rows = holdings(state).sort((a, b) => (ascending ? a.value - b.value : b.value - a.value));
  const trades = activity(state);
  const changed = new Set(trades.filter((trade) => trade.date >= market.dates[0]).map((trade) => trade.symbol));
  const unrealized = rows.reduce((sum, row) => sum + row.pnl, 0);
  return <PageSection title="Holdings & Performance" detail="Fictional USD ledger · EUR display uses a fixed €0.92 per USD">
    <div className={styles.cards}>
      <MetricCard label="Portfolio NAV" value={usd(nav)} />
      <MetricCard label="Realized P&L" value={usd(market.realized)} />
      <MetricCard label="Unrealized P&L" value={usd(unrealized)} />
    </div>
    <div className={styles.controls}>
      <label>Exposure display <select value={unit} onChange={(e) => setUnit(e.target.value as typeof unit)}><option value="weight">NAV %</option><option value="eur">EUR</option></select></label>
      <button className="secondary-button" onClick={() => setAscending(!ascending)}>Exposure {ascending ? "low to high" : "high to low"}</button>
    </div>
    <Table><thead><tr><th scope="col">Issuer</th><th scope="col">Shares</th><th scope="col" aria-sort={ascending ? "ascending" : "descending"}>{unit === "weight" ? "NAV %" : "Value EUR"}</th><th scope="col">Avg. cost USD</th><th scope="col">Mark USD</th><th scope="col">Open P&L USD</th></tr></thead>
      <tbody>{rows.map((row) => <tr key={row.symbol} data-changed={changed.has(row.symbol)}>
        <th scope="row"><Link href={companyUrl(row.symbol)}>{instruments[row.symbol].name}</Link>{changed.has(row.symbol) && <small>Replay fill</small>}</th><td>{row.shares}</td>
        <td>{unit === "weight" ? percent(row.value / nav) : eur(row.value)}</td><td>{usd(row.basis / row.shares)}</td><td>{usd(row.close)}</td><td>{usd(row.pnl)}</td>
      </tr>)}<tr><th scope="row">Cash</th><td>—</td><td>{unit === "weight" ? percent(state.cash / nav) : eur(state.cash)}</td><td>—</td><td>—</td><td>—</td></tr></tbody></Table>
    <p>Total P&L <strong>{usd(nav - market.capital)}</strong> · Initial funding {usd(market.capital)}.</p>
    <hr className={styles.rule}/><SectionHeading title="Matched USD performance" />
    <label className={styles.controls}>Window <select value={period} onChange={(e) => setPeriod(e.target.value)}><option value="all">Since opening mark</option><option value="60">Last 60 observations</option></select></label>
    <MatchedChart data={stats.points} />
    <div className={styles.cards}>
      <MetricCard label="Portfolio return" value={percent(stats.total)} /><MetricCard label="Benchmark return" value={percent(stats.benchmarkReturn)} />
      <MetricCard label="Sharpe · zero cash hurdle" value={number(stats.sharpe)} /><MetricCard label="Information ratio" value={number(stats.informationRatio)} />
    </div>
    <p className={styles.method}>Same replay dates in USD. Benchmark equally weights all 48 synthetic equities, rebalances daily and omits costs. Sharpe and information ratio use sample daily deviations and √252 annualization. Return begins at first marked NAV after opening fees. Total P&L includes those fees. No later external flows.</p>
  </PageSection>;
}

export function RiskPage() {
  const state = useReplay();
  const stats = performance(state);
  const analysis = risk(state);
  const [choice, select] = useState(0);
  const point = analysis.frontier[Math.min(choice, analysis.frontier.length - 1)];
  const rows = holdings(state).sort((a, b) => b.value - a.value);
  const nav = state.points.at(-1)!.net_liquidation * 100;
  const allocation: Record<string, number> = { Cash: state.cash };
  for (const holding of rows) {
    const sector = instruments[holding.symbol].sector;
    allocation[sector] = (allocation[sector] ?? 0) + holding.value;
  }
  return <PageSection title="Portfolio Risk" detail="Risk estimates from the fictional ledger and matched USD benchmark.">
    <div className={styles.cards}>
      <MetricCard label="Beta vs. benchmark" value={number(stats.beta)} /><MetricCard label="Annualized volatility" value={percent(stats.volatility)} />
      <MetricCard label="Largest name" value={percent(rows[0].value / nav)} /><MetricCard label="Cash weight" value={percent(state.cash / nav)} />
    </div>
    <SectionHeading title="Sector allocation" />
    <div className={styles.stack}>{Object.entries(allocation).sort((a,b) => b[1]-a[1]).map(([name,value]) => <div className={styles.bar} key={name}><span>{name}</span><meter min={0} max={1} value={value / nav} aria-label={name}/><strong>{percent(value / nav)}</strong></div>)}</div>
    <hr className={styles.rule}/><SectionHeading title="Holdings correlation" description="Pearson correlations across 59 aligned daily close returns." />
    <Table><thead><tr><th scope="col">Issuer</th>{analysis.symbols.map((symbol) => <th scope="col" key={symbol}>{symbol}</th>)}</tr></thead>
      <tbody>{analysis.correlation.map((row, i) => <tr key={analysis.symbols[i]}><th scope="row">{analysis.symbols[i]}</th>{row.map((value,j) => <td key={analysis.symbols[j]}>{number(value)}</td>)}</tr>)}</tbody></Table>
    <hr className={styles.rule}/><SectionHeading title="Estimated efficient frontier" description="Equities only · 60 closes · long only · fully invested · 25-point weight increments." />
    {point ? <><label className={styles.controls}>Frontier portfolio <select value={Math.min(choice, analysis.frontier.length - 1)} onChange={(event) => select(Number(event.target.value))}>
      {analysis.frontier.map((row, i) => <option value={i} key={i}>{percent(row.volatility)} annualized volatility</option>)}
    </select></label><p>Estimated annual return <strong>{percent(point.expected)}</strong> · Estimated annual volatility <strong>{percent(point.volatility)}</strong></p>
    <Table><thead><tr><th scope="col">Issuer</th><th scope="col">Estimated weight</th></tr></thead><tbody>{analysis.symbols.map((symbol,i) => <tr key={symbol}><th scope="row">{instruments[symbol].name}</th><td>{percent(point.weights[i])}</td></tr>)}</tbody></Table>
    <p className={styles.method}>Nondominated points from {analysis.simulatedCandidates} weight combinations. Expected returns use historical arithmetic means × 252. Covariance uses the same sample and annualization. The fixture universe contains individual equities, so fund overlap is unavailable.</p></> : <p className={styles.method}>The frontier is available for portfolios with up to six equity positions. Allocation and correlation remain available.</p>}
  </PageSection>;
}
