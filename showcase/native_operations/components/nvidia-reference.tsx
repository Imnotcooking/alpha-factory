"use client";

import { useState } from "react";
import { PriceSeriesChart } from "./price-series-chart";
import IndustryChainDiagram from "./industry-chain-diagram";
import { PageSection, Table, routes } from "./portfolio-pages";
import { MetricCard, SectionHeading } from "./primitives";
import { competitiveContext, filing, filingDate, financials, nvidiaChain, priorRevenueSource } from "@/lib/nvidia-reference";
import styles from "./portfolio-pages.module.css";

const amount = (value: number) => new Intl.NumberFormat("en-US").format(value);

export function NvidiaReference() {
  const [focus, setFocus] = useState(nvidiaChain.focus);
  const metrics = {revenue:"Revenue",operating:"Operating income",net:"Net income",cashFlow:"Operating cash flow",debt:"Debt",
    margin:"Net margin",growth:"Revenue growth"} as const;
  const [metric, setMetric] = useState<keyof typeof metrics>("revenue");
  const metricName = metrics[metric];
  const percentage = metric === "margin" || metric === "growth";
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
    <SectionHeading title="Reported annual financials" description="Five fiscal years of reported statements · currency figures in USD millions · filing dates shown per row." />
    <label className={styles.controls}>Reported metric <select value={metric} onChange={event => setMetric(event.target.value as typeof metric)}>
      {Object.entries(metrics).map(([key,label]) => <option value={key} key={key}>{label}</option>)}
    </select></label>
    <PriceSeriesChart points={financials.map(row => ({date:row.date,as_of:`${row.date}T00:00:00Z`,currency:"USD",
      net_liquidation:percentage ? row[metric]*100 : row[metric]/1000,cash:null,daily_pnl:null,position_count:0}))}
      label={`${metricName} · ${percentage ? "%" : "USD billions"}`} unit={percentage ? "percent" : "USD billions"} description={`Reported NVIDIA fiscal-year ${metricName.toLowerCase()}`} locale="en" priceSeries />
    <Table><thead><tr>{["Fiscal year ended","Revenue","Operating income","Net income","Net margin","Revenue growth","Operating cash flow","Debt","Source"].map(label => <th key={label} scope="col">{label}</th>)}</tr></thead>
      <tbody>{financials.map(row => <tr key={row.year}><th scope="row">{row.year} · {row.date}</th>
        <td>{amount(row.revenue)}</td><td>{amount(row.operating)}</td><td>{amount(row.net)}</td>
        <td>{(100*row.margin).toFixed(1)}%</td><td>{(100*row.growth).toFixed(1)}%</td>
        <td>{amount(row.cashFlow)}</td><td>{amount(row.debt)}</td>
        <td><a href={row.incomeSource}>Statements · {filingDate(row.incomeSource)}</a>{row.debtSource !== row.incomeSource && <> · <a href={row.debtSource}>Debt · {filingDate(row.debtSource)}</a></>}</td>
      </tr>)}</tbody></Table>
    <p className={styles.method}>Debt uses the carrying value of current and noncurrent borrowings, excluding leases. Revenue growth uses the prior fiscal year. <a className={styles.inlineLink} href={priorRevenueSource}>FY2021 revenue denominator</a>.</p>
    <p className={styles.method}>This dated case study uses reported figures and public evidence links. It contains no market-price feed or valuation estimate.</p>
  </PageSection>;
}
