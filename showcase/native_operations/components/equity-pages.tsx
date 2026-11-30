"use client";
import Link from "next/link";
import { useState } from "react";
import { GlassPanel, MetricCard, SectionHeading } from "./primitives";
import { ReplayValuation } from "./replay-valuation";
import { companyFinancials, extendedTechnicals, financialBasisLabels, financialTrend, technicalPlot, valuationBaseline, type FinancialBasis, type TechnicalMetric } from "@/lib/company-replay";
import { PriceSeriesChart } from "./price-series-chart";
import { PageSection, Table, companyUrl, routes } from "./portfolio-pages";
import { candidates, eur, number, percent, prices, technicals, usd } from "@/lib/analytics";
import { closeAt, dateAt, holdings, instruments, market, fxRate, researchLink } from "@/lib/operations-replay";
import { watchlist } from "@/lib/replay-records";
import { updateReplay, useReplay } from "@/lib/replay-session";
import styles from "./portfolio-pages.module.css";
import scenarioStyles from "./valuation-scenarios.module.css";

export function EquityPage() {
  const state = useReplay();
  const [expanded, expand] = useState(false);
  const [threshold, setThreshold] = useState("0");
  const [descending, setDescending] = useState(true);
  const [exposureUnit, setExposureUnit] = useState("weight");
  const translation = fxRate(dateAt(state));
  const nav = state.points.at(-1)!.net_liquidation * 100;
  const rows = holdings(state).sort((a, b) => descending ? b.value - a.value : a.value - b.value).filter((row) => 100 * row.value / nav >= Number(threshold));
  return <PageSection title="Equity Research" detail="Held issuers, visitor watchlist and a snapshot of the published momentum criterion.">
    <div className={styles.controls}><Link className={styles.inlineLink} href={companyUrl("NVDA")}>NVIDIA · public filings and supply-chain case study →</Link></div>
    <SectionHeading title="Holdings" description="Closing technicals and trailing P/E use the same replay date and statements available by that date. The forward P/E scenario assumes 5% earnings growth." />
    <label className={styles.controls}>Minimum NAV weight <select value={threshold} onChange={e => setThreshold(e.target.value)}>
      <option value="0">All holdings</option><option value="10">10%</option><option value="20">20%</option><option value="30">30%</option>
    </select></label>
    <div className={styles.controls}><label>Exposure unit <select value={exposureUnit} onChange={event => setExposureUnit(event.target.value)}>
      <option value="weight">NAV %</option><option value="eur">EUR</option></select></label>
      <button className="secondary-button" onClick={() => setDescending(!descending)}>Exposure {descending ? "high to low" : "low to high"}</button>
    </div>
    {rows.length ? <Table><thead><tr>{["Issuer",exposureUnit === "weight" ? "NAV weight" : "Exposure EUR","Close USD","SMA50","From 52-week closing high","Trailing P/E","Forward P/E scenario"].map(label => <th scope="col" key={label} aria-sort={label === "NAV weight" || label === "Exposure EUR" ? descending ? "descending" : "ascending" : undefined}>{label}</th>)}</tr></thead>
      <tbody>{rows.map(row => {
        const isEquity = Object.hasOwn(market.filings,row.symbol);
        const technical = technicals(state,row.symbol);
        const eps = isEquity ? companyFinancials(state,row.symbol).eps : null;
        const multiple = eps !== null && eps > 0 ? row.close / 100 / eps : null;
        const unavailable = eps === null ? "Fund · not applicable" : eps < 0 ? "Loss · not meaningful" : "Zero EPS · not meaningful";
        return <tr key={row.symbol}><th scope="row"><Link href={isEquity ? companyUrl(row.symbol) : "/analysis/risk/#fund-overlap"}>{instruments[row.symbol].name}</Link></th>
          <td>{exposureUnit === "weight" ? percent(row.value / nav) : eur(row.value,translation)}</td><td>{usd(row.close)}</td><td>{usd(technical.sma50)}</td>
          <td>{percent(technical.fromHigh)}</td><td>{multiple === null ? unavailable : number(multiple)}</td><td>{multiple === null ? unavailable : number(multiple/1.05)}</td></tr>;
      })}</tbody></Table> : <p>No holdings meet this weight.</p>}
    <hr className={styles.rule}/><SectionHeading title="Watchlist" description="Watchlist changes stay in this browser tab and reset with the demo." />
    <label className={styles.controls}>Add issuer <select value="" onChange={event => {
      const symbol = event.target.value;
      if (symbol) updateReplay(latest => ({ ...latest, watchlist: [...watchlist(latest), symbol] }));
    }}><option value="">Choose an issuer</option>{market.instruments.filter(item => Object.hasOwn(market.filings,item.symbol) && !watchlist(state).includes(item.symbol))
      .map(item => <option key={item.symbol} value={item.symbol}>{item.name}</option>)}</select></label>
    {watchlist(state).length ? <ul className={styles.records}>{watchlist(state).map(symbol => <li key={symbol}>
      <Link className={styles.inlineLink} href={Object.hasOwn(market.filings,symbol) ? companyUrl(symbol) : "/analysis/risk/#fund-overlap"}>{instruments[symbol].name}</Link>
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

const technicalNames: Record<TechnicalMetric, string[]> = {
  price: ["Close","SMA45","SMA50","SMA200"], momentum: ["12–1 momentum"], volatility: ["HV20","HV60"],
};
const seriesColors = ["#6dd9d0","#eec785","#bdc9ff","#e8a2db"];

function TechnicalChart({ rows, metric }: { rows: ReturnType<typeof technicalPlot>; metric: TechnicalMetric }) {
  const [inspected, setInspected] = useState<string>();
  const populated = rows.flatMap(row => row.values).filter((value): value is number => value !== null);
  if (!populated.length) return <p>This range does not have enough preceding closes for this measure.</p>;
  const low = Math.min(...populated), high = Math.max(...populated);
  const spread = Math.max(high - low, Math.abs(high)*.02, .01);
  const x = (i:number) => 70 + i*610 / Math.max(1,rows.length-1);
  const y = (value:number) => 237-(value-(low-.08*spread))*205/(1.16*spread);
  const detail = rows.find(row => row.date === inspected) ?? rows.at(-1)!;
  const names = technicalNames[metric];
  const format = (value: number | null) => value === null ? "Insufficient history" : metric === "price" ? usd(value*100) : percent(value/100);
  const ticks = [low,(low+high)/2,high];
  return <figure className={scenarioStyles.technicalChart} aria-label={`${names.join(", ")} chart`}>
    <svg viewBox="0 0 720 272" role="img" aria-label={`Historical synthetic ${metric} chart`}>
      {ticks.map((tick,i) => <g key={i}><line x1="70" x2="680" y1={y(tick)} y2={y(tick)} className="chart-gridline" />
        <text x="63" y={y(tick)+4} textAnchor="end" className="chart-axis-label">{format(tick)}</text></g>)}
      {names.map((name,series) => {
        let drawing = false;
        const path = rows.map((row,i) => {
          const point = row.values[series];
          if (point === null) {drawing=false;return "";}
          const mark = `${drawing ? "L" : "M"}${x(i).toFixed(2)},${y(point).toFixed(2)}`;
          drawing = true;
          return mark;
        }).join(" ");
        const mark = detail.values[series];
        return <g key={name}><path d={path} fill="none" stroke={seriesColors[series]} strokeWidth="2" />
          {mark !== null && <circle r="3.5" cx={x(rows.indexOf(detail))} cy={y(mark)} fill={seriesColors[series]} />}</g>;
      })}
      {[0,rows.length-1].map((i,end) => <text key={end} x={x(i)} y="262" textAnchor={end ? "end" : "start"} className="chart-axis-label">{rows[i].date}</text>)}
    </svg>
    <figcaption><label>Inspect technical observation <select value={detail.date} onChange={event => setInspected(event.target.value)}>
      {rows.slice().reverse().map(row => <option key={row.date}>{row.date}</option>)}</select></label>
      <dl className={scenarioStyles.technicalReadout}>{names.map((name,index) => <div key={name}>
        <dt><span style={{color:seriesColors[index]}}>● </span>{name}</dt><dd>{format(detail.values[index])}</dd>
      </div>)}</dl>
    </figcaption>
  </figure>;
}

export function CompanyPage({ symbol }: { symbol: string }) {
  const state = useReplay();
  const issuer = instruments[symbol];
  const [financialBasis, setFinancialBasis] = useState<FinancialBasis>("quarterly");
  const [valuationBasis, setValuationBasis] = useState<FinancialBasis>("annual");
  const [technicalMetric, setTechnicalMetric] = useState<TechnicalMetric>("price");
  const [priceWindow, setPriceWindow] = useState("60");
  const [financialMetric, setFinancialMetric] = useState<"sales"|"earnings"|"equity">("sales");
  const history = prices(state,symbol);
  const technical = technicals(state,symbol);
  const extended = extendedTechnicals(history);
  const {statements} = companyFinancials(state,symbol);
  const financials = financialTrend(statements,financialBasis).slice(financialBasis === "annual" ? -5 : -20);
  const labels = financialBasisLabels;
  const research = researchLink(process.env.NEXT_PUBLIC_ADMISSIONS_RESEARCH_URL, market.seedPlan.factor, symbol);
  const planQuery = new URLSearchParams({ project: market.project, instrument: symbol,
    factor: market.seedPlan.factor, evidence: market.baseline.evidence_id });
  const close = closeAt(state,symbol);
  const peers = market.instruments.filter(item => Object.hasOwn(market.filings,item.symbol) && item.sector === issuer.sector && item.symbol !== symbol).slice(0,3);
  return <PageSection title={issuer.name} detail={`${symbol} · ${issuer.sector} · ${dateAt(state)}`} back={routes.equity}>
    <div className={styles.cards}><MetricCard label="Closing mark" value={usd(close)} />
      <MetricCard label="20-session moving average" value={usd(history.slice(-20).reduce((sum,row) => sum + row.close, 0) / 20)} />
      <MetricCard label="12–1 price return" value={percent(candidates(state).find(([key]) => key === symbol)![1])} /></div>
    <div className={styles.controls}><Link className="primary-button" href={`/plan?${planQuery}`}>Add to simulated plan</Link>
      {research && <a className={styles.inlineLink} href={research}>Open Research baseline</a>}</div>
    <details><summary>Research provenance</summary><p className={styles.method}>{market.version} · {market.baseline.evidence_id}</p>
      <p className={styles.identifier}>Baseline run {market.baseline.run_id}</p><p>Criterion version {market.baseline.factor_version} · 252 / 21 session closes.</p></details>
    <SectionHeading title="Price and technicals" />
    <div className={styles.cards}>
      <MetricCard label="Session move" value={percent(technical.dayMove)} />
      <MetricCard label="SMA45" value={extended.sma45 === null ? "Insufficient history" : usd(extended.sma45)} />
      <MetricCard label="SMA50" value={usd(technical.sma50)} />
      <MetricCard label="SMA200" value={usd(technical.sma200)} />
      <MetricCard label="HV20 annualized" value={percent(extended.hv20)} />
      <MetricCard label="HV60 annualized" value={percent(extended.hv60)} />
      <MetricCard label="RSI 14" value={number(technical.rsi)} />
      <MetricCard label="From 52-week closing high" value={percent(technical.fromHigh)} />
    </div>
    <div className={styles.controls}>
      <label>Price range <select value={priceWindow} onChange={event => setPriceWindow(event.target.value)}>
        <option value="60">60 sessions</option><option value="252">252 sessions</option>
        <option value="all">Full seeded history · up to five years</option>
      </select></label>
      <label>Technical chart <select value={technicalMetric} onChange={event => setTechnicalMetric(event.target.value as TechnicalMetric)}>
        <option value="price">Price and moving averages</option><option value="momentum">12–1 momentum</option>
        <option value="volatility">Historical volatility (HV20 and HV60)</option>
      </select></label>
    </div>
    <TechnicalChart rows={technicalPlot(history, priceWindow === "all" ? history.length : Number(priceWindow),technicalMetric)} metric={technicalMetric} />
    <p className={styles.method}>Moving averages and technical charts use daily closing marks rounded to cents. 12–1 momentum divides the close 21 sessions ago by the close 252 sessions ago, less one. HV uses sample daily log returns annualized to 252 sessions. Charts begin when the required history is available.</p>
    <hr className={styles.rule}/><SectionHeading title="Financial trends" description="Only statements published by the replay session are included. Annual and trailing twelve month flows sum four quarters. Balance sheet figures use the period-end statement." />
    <label className={styles.controls}>Frequency <select value={financialBasis} onChange={event => setFinancialBasis(event.target.value as FinancialBasis)}>
      {Object.entries(labels).map(([value,label]) => <option key={value} value={value}>{label}</option>)}</select></label>
    <label className={styles.controls}>Financial metric <select value={financialMetric} onChange={event => setFinancialMetric(event.target.value as typeof financialMetric)}>
      <option value="sales">Sales</option><option value="earnings">Earnings</option><option value="equity">Book equity</option>
    </select></label>
    <PriceSeriesChart points={financials.map(row => ({ date:row.date,as_of:`${row.date}T00:00:00Z`,currency:"USD",net_liquidation:row[financialMetric]/1e9,
      cash:null,daily_pnl:null,position_count:0 }))} label={`${labels[financialBasis]} financial metric`} locale="en" description="Fictional issuer financial trends" priceSeries unit="USD billions" />
    <Table><thead><tr><th scope="col">Period ended</th><th scope="col">Published by</th><th scope="col">Sales USD m</th><th scope="col">Earnings USD m</th><th scope="col">Book equity USD m</th></tr></thead>
      <tbody>{financials.slice().reverse().map(row => <tr key={row.date}><th scope="row">{row.date}</th><td>{row.published}</td><td>{(row.sales/1e6).toFixed(1)}</td><td>{(row.earnings/1e6).toFixed(1)}</td><td>{(row.equity/1e6).toFixed(1)}</td></tr>)}</tbody></Table>
    <hr className={styles.rule}/>
    <label className={styles.controls}>Valuation baseline <select value={valuationBasis} onChange={event => setValuationBasis(event.target.value as FinancialBasis)}>
      {Object.entries(labels).map(([value,label]) => <option key={value} value={value}>{label}</option>)}</select></label>
    <ReplayValuation key={symbol} baseline={valuationBaseline(state,symbol,valuationBasis)} basis={valuationBasis} />
    <hr className={styles.rule}/><SectionHeading title="Same-sector peers" description="Peer group uses the synthetic sector classification." />
    <ul className={styles.records}>{peers.map(peer => <li key={peer.symbol}><Link href={companyUrl(peer.symbol)} className={styles.inlineLink}>{peer.name}</Link><strong>{usd(closeAt(state,peer.symbol))}</strong></li>)}</ul>
  </PageSection>;
}
