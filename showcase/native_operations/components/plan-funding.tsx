import { percent, usd } from "@/lib/analytics";
import { comparePlan } from "@/lib/plan-comparison";
import { dateAt, instruments, remainingCost, type Plan, type Replay } from "@/lib/operations-replay";
import { Table } from "./portfolio-table";
import styles from "./plan-funding.module.css";

export function PlanFunding({ state, plan }: { state: Replay; plan: Plan | null }) {
  const estimate = plan && comparePlan(state,plan);
  const reserves = remainingCost(state.plans);
  return <section className={styles.panel} aria-label="Draft cash preview">
    <header><h3>Cash preview</h3><span>{dateAt(state)} · USD</span></header>
    <dl className={styles.flows}>
      <div><dt>Snapshot cash</dt><dd>{usd(state.cash)}</dd></div>
      <div><dt>Adds · maximum cost</dt><dd>{estimate ? usd(-estimate.adds) : "Needs valid draft"}</dd></div>
      <div><dt>Trims · hypothetical proceeds</dt><dd>{estimate ? usd(estimate.trims) : "Needs valid draft"}</dd></div>
      <div><dt>After draft · model</dt><dd>{estimate ? usd(estimate.nextCash) : "Needs valid draft"}</dd></div>
    </dl>
    <details open><summary>Funding &amp; assumptions</summary>
      <p>Confirmed adds reserve <strong>{usd(reserves)}</strong>. Unreserved cash before the draft is <strong>{usd(state.cash-reserves)}</strong>.
        {estimate && <> After reserving draft buys, the amount is <strong>{usd(estimate.unreserved)}</strong>.</>}</p>
      <p>Unfilled trims stay out of buying power. The preview assumes all draft levels fill at their limits with zero fees and marks projected shares at the current simulated close.</p>
    </details>
  </section>;
}

export function PlanComparison({state,plan,alternative,alternativeIsDraft}: {
  state: Replay; plan: Plan; alternative: Plan | null; alternativeIsDraft: boolean;
}) {
  const row = comparePlan(state,plan);
  const otherRow = alternative && comparePlan(state,alternative);
  return <section className={styles.comparison} aria-label="Add and trim comparison">
    <header><h3>Current vs. draft</h3><span>Marked at {usd(row.mark)} per share</span></header>
    <Table>
      <thead><tr><th scope="col">Position</th><th scope="col">Shares</th><th scope="col">Value USD</th><th scope="col">NAV weight</th></tr></thead>
      <tbody>
        <tr><th scope="row">Current · {instruments[plan.symbol].name}</th><td>{row.current}</td><td>{usd(row.current*row.mark)}</td><td>{percent(row.current*row.mark/row.nav)}</td></tr>
        <tr data-changed="true"><th scope="row">Draft {plan.side === "trim" ? "trim" : "add"}</th><td>{row.change>0?"+":""}{row.change}</td><td>{usd(row.change*row.mark)}</td><td>—</td></tr>
        <tr><th scope="row">Projected after draft</th><td>{row.projectedShares}</td><td>{usd(row.projectedShares*row.mark)}</td><td>{percent(row.projectedShares*row.mark/row.estimateNav)}</td></tr>
        {otherRow && <tr><th scope="row">After {alternative?.side === "trim" ? "trim" : "add"} {alternativeIsDraft ? "draft" : "example"}</th>
          <td>{otherRow.projectedShares}</td><td>{usd(otherRow.projectedShares*otherRow.mark)}</td><td>{percent(otherRow.projectedShares*otherRow.mark/otherRow.estimateNav)}</td></tr>}
      </tbody>
    </Table>
    {otherRow && <p>Each projection starts from the same holdings and cash. The two sides are separate scenarios.</p>}
    {row.pending !== 0 && <p>Existing open levels net to {row.pending>0?"+":""}{row.pending} shares for this issuer. Comparison isolates this draft.</p>}
    {plan.side === "trim" && <p>Shares available to trim after open reservations: <strong>{row.heldToTrim}</strong>.</p>}
  </section>;
}
