"use client";

import { useState } from "react";
import { SectionHeading, MetricCard } from "./primitives";
import { Table } from "./portfolio-table";
import { equityWeights, fundWeights, overlap } from "@/lib/fund-overlap";
import { instruments, market, type Replay } from "@/lib/operations-replay";
import { percent } from "@/lib/analytics";
import styles from "./portfolio-pages.module.css";

export function FundOverlap({ state }: { state: Replay }) {
  const [selected, select] = useState(market.funds[0].id);
  const [comparison, compare] = useState("portfolio");
  const selectedFund = market.funds.find(fund => fund.id === selected)!;
  const portfolio = equityWeights(state);
  const otherFund = market.funds.find(fund => fund.id === comparison);
  const other = otherFund ? fundWeights(otherFund) : portfolio;
  const left = fundWeights(selectedFund);
  const rows = selectedFund.holdings.filter(row => other[row.symbol]);
  return <section id="fund-overlap" className={styles.riskAnchor}>
    <SectionHeading title="Fund look-through and overlap" description="Explore modeled funds constructed from the shared equity universe. These funds are scenarios outside the replay ledger." />
    <div className={styles.controls}>
      <label>Fund <select value={selected} onChange={event => select(event.target.value)}>
        {market.funds.map(fund => <option key={fund.id} value={fund.id}>{fund.name}</option>)}</select></label>
      <label>Compare against <select value={comparison} onChange={event => compare(event.target.value)}>
        <option value="portfolio">Current equity sleeve</option>{market.funds.map(fund => <option value={fund.id} key={fund.id}>{fund.name}</option>)}
      </select></label>
    </div>
    <div className={styles.cards}>
      <MetricCard label="Weighted overlap" value={percent(overlap(left,other))} />
      <MetricCard label="Shared constituents" value={String(rows.length)} />
    </div>
    {rows.length ? <Table><thead><tr><th scope="col">Shared issuer</th><th scope="col">Selected weight</th><th scope="col">Comparison weight</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.symbol}><th scope="row">{instruments[row.symbol].name}</th>
        <td>{percent(row.weight)}</td><td>{percent(other[row.symbol])}</td></tr>)}</tbody></Table>
      : <p>No shared constituents at this replay date.</p>}
    <details><summary>All selected-fund constituents</summary>
      <Table><thead><tr><th scope="col">Issuer</th><th scope="col">Fund weight</th></tr></thead>
        <tbody>{selectedFund.holdings.map(row => <tr key={row.symbol}><th scope="row">{instruments[row.symbol].name}</th><td>{percent(row.weight)}</td></tr>)}</tbody></Table>
    </details>
    <p className={styles.method}>Sum of the smaller weight for each common issuer. Both comparison sleeves sum to 100%. Portfolio cash is excluded from the equity sleeve. The scenario assumes equal-weight constituents and has no derivatives or fund fees.</p>
  </section>;
}
