"use client";
import Link from "next/link";
import { useMemo, useState } from "react";
import { Table } from "./portfolio-table";
import { FundOverlap } from "./fund-overlap";
import { PortfolioFrontier } from "./portfolio-frontier";
import { frontierInputs } from "@/lib/frontier-replay";
import { GlassPanel, MetricCard, SectionHeading } from "./primitives";
import { useReplay } from "@/lib/replay-session";
import { holdings, instruments, market, dateAt, fxRate } from "@/lib/operations-replay";
import { activity, eur, number, percent, performance, correlationFrom, usd, type Benchmark } from "@/lib/analytics";
import styles from "./portfolio-pages.module.css";

export const routes = {
  holdings: "/analysis/holdings", risk: "/analysis/risk", equity: "/analysis/equity",
  journal: "/learn/journal", calendar: "/calendar",
};
export const companyUrl = (symbol: string) => market.funds.some(fund => fund.id === symbol)
  ? `${routes.risk}/#fund-overlap` : `${routes.equity}/${symbol}`;
export { Table };
export function PageSection({ title, detail, back = "/analysis", children, disclosure = "Simulated data" }: {
  title: string; detail?: string; back?: string; children: React.ReactNode; disclosure?: string;
}) {
  return <div className={styles.stack}>
    <Link className={styles.inlineLink} href={back}>← {back === "/analysis" ? "Analysis" : back === routes.equity ? "Equity Research" : "Home"}</Link>
    <GlassPanel><SectionHeading eyebrow={disclosure} title={title} description={detail} />{children}</GlassPanel>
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
  const [currency, setCurrency] = useState<"USD" | "EUR">("EUR");
  const [benchmark, setBenchmark] = useState<Benchmark>("market");
  const translation = fxRate(dateAt(state));
  const nav = Math.round(state.points.at(-1)!.net_liquidation * 100);
  const window = period === "60" ? 60 : undefined;
  const comparisons = (["market","technology"] as const).map(id => ({
    id, name:id === "market" ? "Broad equity market" : "Technology sector", stats:performance(state,window,currency,id),
  }));
  const stats = comparisons.find(item=>item.id===benchmark)!.stats;
  const rows = holdings(state).sort((a, b) => (ascending ? a.value - b.value : b.value - a.value));
  const trades = activity(state);
  const changed = new Set(trades.filter((trade) => trade.date >= market.dates[0]).map((trade) => trade.symbol));
  const unrealized = rows.reduce((sum, row) => sum + row.pnl, 0);
  return <PageSection title="Holdings & Performance" detail="Fictional USD ledger · EUR exposure uses the selected date’s synthetic FX">
    <div className={styles.cards}>
      <MetricCard label="Portfolio NAV" value={usd(nav)} />
      <MetricCard label="Realized P&L" value={usd(state.realized)} />
      <MetricCard label="Unrealized P&L" value={usd(unrealized)} />
    </div>
    <div className={styles.controls}>
      <label>Exposure display <select value={unit} onChange={(e) => setUnit(e.target.value as typeof unit)}><option value="weight">NAV %</option><option value="eur">EUR</option></select></label>
      <button className="secondary-button" onClick={() => setAscending(!ascending)}>Exposure {ascending ? "low to high" : "high to low"}</button>
    </div>
    <Table><thead><tr><th scope="col">Issuer</th><th scope="col">Shares</th><th scope="col" aria-sort={ascending ? "ascending" : "descending"}>{unit === "weight" ? "NAV %" : "Value EUR"}</th><th scope="col">Cost basis USD</th><th scope="col">Mark USD</th><th scope="col">Open P&L USD</th></tr></thead>
      <tbody>{rows.map((row) => <tr key={row.symbol} data-changed={changed.has(row.symbol)}>
        <th scope="row"><Link href={companyUrl(row.symbol)}>{instruments[row.symbol].name}</Link>{changed.has(row.symbol) && <small>Replay fill</small>}</th><td>{row.shares}</td>
        <td>{unit === "weight" ? percent(row.value / nav) : eur(row.value, translation)}</td><td>{usd(row.basis)}</td><td>{usd(row.close)}</td><td>{usd(row.pnl)}</td>
      </tr>)}<tr><th scope="row">Cash</th><td>—</td><td>{unit === "weight" ? percent(state.cash / nav) : eur(state.cash, translation)}</td><td>—</td><td>—</td><td>—</td></tr></tbody></Table>
    <p>Total P&L <strong>{usd(nav - market.capital)}</strong> · Initial funding {usd(market.capital)}.</p>
    <hr className={styles.rule}/><SectionHeading title={`Matched ${currency} performance`} />
    <div className={styles.controls}>
      <label>Window <select value={period} onChange={e => setPeriod(e.target.value)}><option value="all">Since opening mark</option><option value="60">Last 60 observations</option></select></label>
      <label>Benchmark <select value={benchmark} onChange={e => setBenchmark(e.target.value as Benchmark)}>
        <option value="market">Broad synthetic equity market</option><option value="technology">Synthetic technology sector</option>
      </select></label>
      <label>Comparison currency <select value={currency} onChange={e => setCurrency(e.target.value as typeof currency)}><option>EUR</option><option>USD</option></select></label>
    </div>
    <MatchedChart data={stats.points} />
    <div className={styles.cards}>
      <MetricCard label="Portfolio return" value={percent(stats.total)} /><MetricCard label="Benchmark return" value={percent(stats.benchmarkReturn)} />
      <MetricCard label="Sharpe · zero cash hurdle" value={number(stats.sharpe)} /><MetricCard label="Information ratio" value={number(stats.informationRatio)} />
    </div>
    <Table><thead><tr><th scope="col">Matched benchmark</th><th scope="col">Benchmark return</th><th scope="col">Portfolio excess return</th><th scope="col">Information ratio</th><th scope="col">Beta</th></tr></thead>
      <tbody>{comparisons.map(item => <tr key={item.id}><th scope="row">{item.name}</th>
        <td>{percent(item.stats.benchmarkReturn)}</td><td>{percent(item.stats.total-item.stats.benchmarkReturn)}</td>
        <td>{number(item.stats.informationRatio)}</td><td>{number(item.stats.beta)}</td></tr>)}</tbody></Table>
    <p className={styles.method}>Portfolio and selected benchmark use the same replay dates and comparison currency. Both benchmark portfolios are daily equal weight, price-only and gross of costs. EUR translates both legs using the same dated synthetic FX. Sharpe and information ratio use sample daily deviations and √252 annualization. Return begins at first marked NAV after opening fees. Total P&L includes those fees. No later external flows.</p>
  </PageSection>;
}

export function RiskPage() {
  const state = useReplay();
  const stats = performance(state, undefined, "EUR");
  const [windowSize, setWindow] = useState(252);
  const frontier = useMemo(() => frontierInputs(state, windowSize), [state, windowSize]);
  const correlations = correlationFrom(frontier.covariance_daily);
  const rows = holdings(state).sort((a, b) => b.value - a.value);
  const nav = state.points.at(-1)!.net_liquidation * 100;
  const allocation: Record<string, number> = { Cash: state.cash };
  for (const holding of rows) {
    const sector = instruments[holding.symbol].sector;
    allocation[sector] = (allocation[sector] ?? 0) + holding.value;
  }
  return <PageSection title="Portfolio Risk" detail="Risk estimates from the fictional ledger and matched EUR benchmark.">
    <nav className={styles.riskLinks} aria-label="Risk sections">
      <a href="#risk-allocation">Allocation</a><a href="#risk-correlation">Correlation</a>
      <a href="#fund-overlap">Fund overlap</a><a href="#efficient-frontier">Efficient frontier</a>
    </nav>
    <div className={styles.cards}>
      <MetricCard label="EUR ledger beta" value={number(stats.beta)} /><MetricCard label="EUR ledger volatility" value={percent(stats.volatility)} />
      <MetricCard label="Largest name" value={percent(rows[0].value / nav)} /><MetricCard label="Cash weight" value={percent(state.cash / nav)} />
    </div>
    <div id="risk-allocation" className={styles.riskAnchor}><SectionHeading title="Sector allocation" /></div>
    <div className={styles.stack}>{Object.entries(allocation).sort((a,b) => b[1]-a[1]).map(([name,value]) => <div className={styles.bar} key={name}><span>{name}</span><meter min={0} max={1} value={value / nav} aria-label={name}/><strong>{percent(value / nav)}</strong></div>)}</div>
    <hr className={styles.rule}/><div id="risk-correlation" className={styles.riskAnchor}><SectionHeading title="Holdings correlation" description={`Pearson correlations across the same ${frontier.observations} EUR returns used by the frontier.`} /></div>
    <Table><thead><tr><th scope="col">Asset</th>{frontier.assets.map(asset => <th scope="col" key={asset.asset_id}>{asset.symbol}</th>)}</tr></thead>
      <tbody>{correlations.map((row,i) => <tr key={frontier.assets[i].asset_id}><th scope="row">{frontier.assets[i].symbol}</th>
        {row.map((value,j) => <td key={frontier.assets[j].asset_id}>{number(value)}</td>)}</tr>)}</tbody></Table>
    <hr className={styles.rule}/>
    <FundOverlap state={state} />
    <hr className={styles.rule}/>
    <PortfolioFrontier data={frontier} loading={false} windowSize={windowSize} setWindow={setWindow} zh={false} />
    <p className={styles.method}>The selected portfolio and current weights share the same aligned EUR sample. USD cash is fixed at its replay weight, earns zero interest in USD, and moves in EUR only through the synthetic FX series. The optimizer covers direct equities, the held synthetic fund and USD cash. The held fund and cash stay fixed in candidate allocations. The replay has no option positions.</p>
  </PageSection>;
}
