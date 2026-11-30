"use client";

import { useState } from "react";
import { PriceSeriesChart } from "./price-series-chart";
import IndustryChainDiagram from "./industry-chain-diagram";
import { PageSection, Table, routes } from "./portfolio-pages";
import { MetricCard, SectionHeading } from "./primitives";
import { competitiveContext, filing, financials, nvidiaChain } from "@/lib/nvidia-reference";
import styles from "./portfolio-pages.module.css";

const amount = (value: number) => new Intl.NumberFormat("en-US").format(value);

export function NvidiaReference() {
  const [focus, setFocus] = useState(nvidiaChain.focus);
  const [metric, setMetric] = useState<"revenue" | "operating" | "net">("revenue");
  const metricName = {revenue:"Revenue",operating:"Operating income",net:"Net income"}[metric];
  const edges = focus === nvidiaChain.focus ? nvidiaChain.edges : nvidiaChain.edges.filter(edge => edge.from === focus || edge.to === focus);
  const latest = financials.at(-1)!;
  return <PageSection title="NVIDIA" detail="Real-company reference · NASDAQ: NVDA · separate from the fictional portfolio." back={routes.equity} disclosure="Public filings">
    <div className={styles.cards}>
      <MetricCard label="FY2026 revenue" value={`$${(latest.revenue / 1000).toFixed(2)}bn`} />
      <MetricCard label="FY2026 operating income" value={`$${(latest.operating / 1000).toFixed(2)}bn`} />
      <MetricCard label="FY2026 net income" value={`$${(latest.net / 1000).toFixed(2)}bn`} />
    </div>
    <p>Historical filing snapshot for the year ended 25 January 2026, filed 25 February 2026.
      {" "}<a className={styles.inlineLink} href={filing}>Read NVIDIA’s SEC Form 10-K</a>.</p>
    <SectionHeading title="Supply chain" description="Select and trace a role in the sourced relationship map. Cloud deployments do not identify a procurement contract. Announced future work and analytical competitor links are separately labeled." />
    {focus !== "nvda" && <button className="secondary-button" onClick={() => setFocus("nvda")}>Return to NVIDIA</button>}
    <IndustryChainDiagram key={focus} chain={{...nvidiaChain,focus,edges}} onCenter={(ticker) => {
      const node = nvidiaChain.nodes.find(item => item.ticker === ticker);
      if (node) setFocus(node.id);
    }} />
    <hr className={styles.rule} />
    <SectionHeading title="Competitive context" />
    <p>{competitiveContext.description} <a className={styles.inlineLink} href={competitiveContext.source}>AMD announcement · {competitiveContext.date}</a></p>
    <hr className={styles.rule} />
    <SectionHeading title="Reported annual financials" description="Consolidated income statement excerpts · USD millions · source is the FY2026 10-K above." />
    <label className={styles.controls}>Reported metric <select value={metric} onChange={event => setMetric(event.target.value as typeof metric)}>
      <option value="revenue">Revenue</option><option value="operating">Operating income</option><option value="net">Net income</option>
    </select></label>
    <PriceSeriesChart points={financials.map(row => ({date:row.date,as_of:`${row.date}T00:00:00Z`,currency:"USD",
      net_liquidation:row[metric]/1000,cash:null,daily_pnl:null,position_count:0}))}
      label={`${metricName} · USD billions`} description={`Reported NVIDIA fiscal-year ${metricName.toLowerCase()}`} locale="en" priceSeries />
    <Table><thead><tr><th scope="col">Fiscal year ended</th><th scope="col">Revenue</th><th scope="col">Operating income</th><th scope="col">Net income</th></tr></thead>
      <tbody>{financials.map(row => <tr key={row.year}><th scope="row">{row.year} · {row.date}</th><td>{amount(row.revenue)}</td><td>{amount(row.operating)}</td><td>{amount(row.net)}</td></tr>)}</tbody></Table>
    <p className={styles.method}>This dated case study uses reported figures and public evidence links. It contains no market-price feed or valuation estimate.</p>
  </PageSection>;
}
