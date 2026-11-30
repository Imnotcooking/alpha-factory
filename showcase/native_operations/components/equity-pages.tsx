"use client";
import Link from "next/link";
import { useState } from "react";
import { GlassPanel, MetricCard, SectionHeading } from "./primitives";
import { PriceSeriesChart } from "./price-series-chart";
import { PageSection, Table, companyUrl, routes } from "./portfolio-pages";
import { candidates, discountedValue, percent, prices, usd } from "@/lib/analytics";
import { closeAt, dateAt, holdings, instruments, market, researchLink } from "@/lib/operations-replay";
import { filings, watchlist } from "@/lib/replay-records";
import { updateReplay, useReplay } from "@/lib/replay-session";
import styles from "./portfolio-pages.module.css";

export function EquityPage() {
  const state = useReplay();
  const [expanded, expand] = useState(false);
  const [threshold, setThreshold] = useState("0");
  const nav = state.points.at(-1)!.net_liquidation * 100;
  const rows = holdings(state).sort((a, b) => b.value - a.value).filter((row) => 100 * row.value / nav >= Number(threshold));
  return <PageSection title="Equity Research" detail="Held issuers, visitor watchlist and a snapshot of the published momentum criterion.">
    <div className={styles.controls}><Link className={styles.inlineLink} href={companyUrl("NVDA")}>NVIDIA · public filings and supply-chain case study →</Link></div>
    <SectionHeading title="Holdings" />
    <label className={styles.controls}>Minimum NAV weight <select value={threshold} onChange={e => setThreshold(e.target.value)}>
      <option value="0">All holdings</option><option value="10">10%</option><option value="20">20%</option><option value="30">30%</option>
    </select></label>
    {rows.length ? <Table><thead><tr><th scope="col">Issuer</th><th scope="col">NAV weight</th><th scope="col">Close USD</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.symbol}><th scope="row"><Link href={companyUrl(row.symbol)}>{instruments[row.symbol].name}</Link></th><td>{percent(row.value / nav)}</td><td>{usd(row.close)}</td></tr>)}</tbody></Table> : <p>No holdings meet this weight.</p>}
    <hr className={styles.rule}/><SectionHeading title="Watchlist" description="Watchlist changes stay in this browser tab and reset with the demo." />
    <label className={styles.controls}>Add issuer <select value="" onChange={event => {
      const symbol = event.target.value;
      if (symbol) updateReplay(latest => ({ ...latest, watchlist: [...watchlist(latest), symbol] }));
    }}><option value="">Choose an issuer</option>{market.instruments.filter(item => !watchlist(state).includes(item.symbol))
      .map(item => <option key={item.symbol} value={item.symbol}>{item.name}</option>)}</select></label>
    {watchlist(state).length ? <ul className={styles.records}>{watchlist(state).map(symbol => <li key={symbol}>
      <Link className={styles.inlineLink} href={companyUrl(symbol)}>{instruments[symbol].name}</Link>
      <button aria-label={`Remove ${instruments[symbol].name}`} className="secondary-button"
        onClick={() => updateReplay(latest => ({ ...latest, watchlist: watchlist(latest).filter(item => item !== symbol) }))}>Remove</button>
    </li>)}</ul> : <p>The watchlist is empty.</p>}
    <hr className={styles.rule}/><SectionHeading title="Research candidates" description={`12–1 momentum v${market.baseline.factor_version} · ${dateAt(state)}`} />
    <CandidateList limit={expanded ? 10 : 5} />
    <button className="secondary-button" onClick={() => expand(!expanded)}>{expanded ? "Show top five" : "Show top ten"}</button>
    <p className={styles.method}>Ranked by close 21 sessions ago divided by close 252 sessions ago, minus one. This is a replay-date ranking from the fixed Research criterion. The historical baseline uses a five-session hold and {market.baseline.config.cost_bps} bps cost setting.</p>
  </PageSection>;
}

export function CandidateList({ limit = 5 }: { limit?: number }) {
  const state = useReplay();
  return <ol className={styles.records}>{candidates(state).slice(0, limit).map(([symbol, score]) => <li key={symbol}>
    <Link href={companyUrl(symbol)} className={styles.inlineLink}>{instruments[symbol].name}</Link><strong>{percent(score)}</strong>
  </li>)}</ol>;
}

export function CompanyPage({ symbol }: { symbol: string }) {
  const state = useReplay();
  const issuer = instruments[symbol];
  const [annual, setAnnual] = useState(false);
  const [margin, setMargin] = useState("10"), [growth, setGrowth] = useState("5"), [discount, setDiscount] = useState("10"), [terminal, setTerminal] = useState("2");
  const series = prices(state, symbol).slice(-60);
  const statements = filings(symbol).filter(row => row.published <= dateAt(state)).sort((a,b) => a.period.localeCompare(b.period));
  const last = statements.at(-1)!;
  const sales = statements.slice(-4).reduce((sum,row) => sum + row.sales, 0);
  const dcfInputs = [margin, growth, discount, terminal];
  const value = dcfInputs.every(input => input !== "" && Number.isFinite(Number(input)))
    ? discountedValue(sales, last.shares, Number(margin) / 100, Number(growth) / 100, Number(discount) / 100, Number(terminal) / 100) : null;
  const years = [...new Set(statements.map(row => row.period.slice(0,4)))].reverse().slice(0, 4);
  const financials = annual ? years.flatMap(year => {
    const rows = statements.filter(row => row.period.startsWith(year));
    if (rows.length !== 4) return [];
    return [{ period: year, sales: rows.reduce((sum,row) => sum + row.sales, 0),
      earnings: rows.reduce((sum,row) => sum + row.earnings, 0), equity: rows.at(-1)!.equity }];
  }) : statements.slice(-8).reverse();
  const research = researchLink(process.env.NEXT_PUBLIC_ADMISSIONS_RESEARCH_URL, market.seedPlan.factor, symbol);
  const planQuery = new URLSearchParams({ project: market.project, instrument: symbol,
    factor: market.seedPlan.factor, evidence: market.baseline.evidence_id });
  const close = closeAt(state,symbol);
  const peers = market.instruments.filter(item => item.sector === issuer.sector && item.symbol !== symbol).slice(0,3);
  return <PageSection title={issuer.name} detail={`${symbol} · ${issuer.sector} · ${dateAt(state)}`} back={routes.equity}>
    <div className={styles.cards}><MetricCard label="Closing mark" value={usd(close)} />
      <MetricCard label="20-session moving average" value={usd(series.slice(-20).reduce((sum,row) => sum + row.close, 0) / 20)} />
      <MetricCard label="12–1 price return" value={percent(candidates(state).find(([key]) => key === symbol)![1])} /></div>
    <div className={styles.controls}><Link className="primary-button" href={`/plan?${planQuery}`}>Add to simulated plan</Link>
      {research && <a className={styles.inlineLink} href={research}>Open Research baseline</a>}</div>
    <details><summary>Research provenance</summary><p className={styles.method}>{market.version} · {market.baseline.evidence_id}</p>
      <p className={styles.identifier}>Baseline run {market.baseline.run_id}</p><p>Criterion version {market.baseline.factor_version} · 252 / 21 session closes.</p></details>
    <PriceSeriesChart points={series.map(row => ({ date:row.date, as_of:`${row.date}T23:55:00Z`, currency:"USD", net_liquidation:row.close/100,
      cash:null,daily_pnl:null,position_count:0 }))} label="Synthetic close" locale="en" description="Fictional closing prices in USD" priceSeries />
    <hr className={styles.rule}/><SectionHeading title="Financial trends" description="Only statements published by the replay session are included. Annual flows sum four quarters." />
    <label className={styles.controls}>Frequency <select value={annual ? "annual" : "quarterly"} onChange={event => setAnnual(event.target.value === "annual")}>
      <option value="quarterly">Quarterly</option><option value="annual">Annual</option></select></label>
    <Table><thead><tr><th scope="col">Period</th><th scope="col">Sales USD m</th><th scope="col">Earnings USD m</th><th scope="col">Book equity USD m</th></tr></thead>
      <tbody>{financials.map(row => <tr key={row.period}><th scope="row">{row.period}</th><td>{(row.sales/1e6).toFixed(1)}</td><td>{(row.earnings/1e6).toFixed(1)}</td><td>{(row.equity/1e6).toFixed(1)}</td></tr>)}</tbody></Table>
    <hr className={styles.rule}/><SectionHeading title="Fictional DCF scenario" description="Trailing four-quarter sales × cash-flow margin. Five year-end flows and a terminal perpetuity. Scenario net debt is zero." />
    <div className={styles.controls}>{([["Cash-flow margin %",margin,setMargin],["Growth %",growth,setGrowth],["Discount rate %",discount,setDiscount],["Terminal growth %",terminal,setTerminal]] as const)
      .map(([label,input,setter]) => <label key={label}>{label}<input type="number" step=".5" value={input} onChange={event => setter(event.target.value)} /></label>)}</div>
    {value === null ? <p role="alert">Enter valid percentages, with a positive margin and a discount rate above terminal growth.</p>
      : <MetricCard label="Scenario value per share" value={usd(value * 100)} />}
    <hr className={styles.rule}/><SectionHeading title="Same-sector peers" description="Peer group uses the synthetic sector classification." />
    <ul className={styles.records}>{peers.map(peer => <li key={peer.symbol}><Link href={companyUrl(peer.symbol)} className={styles.inlineLink}>{peer.name}</Link><strong>{usd(closeAt(state,peer.symbol))}</strong></li>)}</ul>
  </PageSection>;
}
