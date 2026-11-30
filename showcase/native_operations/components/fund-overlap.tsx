"use client";

import { useState } from "react";
import { SectionHeading, MetricCard } from "./primitives";
import { Table } from "./portfolio-table";
import { equityWeights, fundWeights, overlap, portfolioLookThrough } from "@/lib/fund-overlap";
import { instruments, market, type Replay } from "@/lib/operations-replay";
import { percent } from "@/lib/analytics";
import styles from "./portfolio-pages.module.css";

export function FundOverlap({ state }: { state: Replay }) {
  const [selected, select] = useState(market.funds[0].id);
  const [comparison, compare] = useState("portfolio");
  const selectedFund = market.funds.find(fund => fund.id === selected)!;
  const portfolio = equityWeights(state);
  const look = portfolioLookThrough(state);
  const shared = Object.keys(look.direct).filter(symbol => look.indirect[symbol]);
  const fundWeight = look.funds.reduce((sum,fund)=>sum+fund.weight,0);
  const otherFund = market.funds.find(fund => fund.id === comparison);
  const other = otherFund ? fundWeights(otherFund) : portfolio;
  const left = fundWeights(selectedFund);
  const rows = selectedFund.holdings.filter(row => other[row.symbol]);
  return <section id="fund-overlap" className={styles.riskAnchor}>
    <SectionHeading title="Fund look-through and overlap" description="Held fund positions are mapped into their synthetic constituents. Compare modeled fund sleeves using the same equity universe." />
    <div className={styles.cards}>
      <MetricCard label="Held fund weight" value={percent(fundWeight)} /><MetricCard label="Direct holdings also held through funds" value={String(shared.length)} />
    </div>
    {look.funds.length > 0 && <details><summary>Current portfolio look-through · % of NAV</summary>
      <p>{look.funds.map(fund=>fund.name).join(", ")}. Cash remains {percent(look.cash)} of NAV.</p>
      <Table><thead><tr><th scope="col">Issuer</th><th scope="col">Direct NAV</th><th scope="col">Through funds</th><th scope="col">Combined NAV</th></tr></thead>
      <tbody>{Object.keys(portfolio).sort((a,b)=>portfolio[b]-portfolio[a]).map(symbol => <tr key={symbol}>
        <th scope="row">{instruments[symbol].name}</th><td>{percent(look.direct[symbol]??0)}</td>
        <td>{percent(look.indirect[symbol]??0)}</td><td>{percent((look.direct[symbol]??0)+(look.indirect[symbol]??0))}</td></tr>)}</tbody></Table>
    </details>}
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
    <p className={styles.method}>Sum of the smaller weight for each common issuer. Both comparison sleeves sum to 100%. The current equity sleeve combines direct and look-through exposures and excludes cash. The scenario assumes equal-weight constituents and has no derivatives or fund fees.</p>
  </section>;
}
