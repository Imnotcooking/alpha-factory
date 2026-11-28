"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { GlassPanel, MetricCard, SectionHeading, StatusBadge } from "@/components/primitives";
import { NavChart } from "@/components/nav-chart";
import { PriceSeriesChart } from "@/components/price-series-chart";
import {
  advance, closeAt, dateAt, disclosure, evidence, filledShares, fresh, holdings, initialDraft,
  instruments, market, remainingCost, review, status, targetShares, type Draft, type Plan, type Replay,
} from "@/lib/operations-replay";
import { updateReplay, useReplay } from "@/lib/replay-session";
import styles from "./operations.module.css";

const currencies = Object.fromEntries(["USD", "EUR"].map((currency) => [
  currency, new Intl.NumberFormat("en", { style: "currency", currency }),
]));
const money = (cents: number, currency = "USD") => currencies[currency].format(cents / 100);
const pct = (value: number) => `${(value * 100).toFixed(2)}%`;
const guided = market.seedPlan.symbol;

function researchLink(factor: string, symbol: string) {
  const base = process.env.NEXT_PUBLIC_ADMISSIONS_RESEARCH_URL;
  if (!base) return null;
  const query = new URLSearchParams({
    project: market.project, factor, record: factor, instrument: symbol, evidence: evidence[factor].evidence,
  });
  return `${base.replace(/\/$/, "")}/Results?${query}`;
}

function EvidenceLink({ factor, symbol }: { factor: string; symbol: string }) {
  const url = researchLink(factor, symbol);
  return <p className={styles.evidence}>
    {url ? <a href={url}>{evidence[factor].label} · Open Research result</a> : evidence[factor].label}
    <small>{evidence[factor].evidence}</small>
  </p>;
}

function Monitor({ state }: { state: Replay }) {
  return <GlassPanel>
    <SectionHeading title="Plan monitoring" description="Simulated closing-price replay" />
    <div className={styles.stack}>
      {state.plans.map((plan) => <article className={styles.plan} key={plan.id}>
        <div className={styles.between}>
          <strong>{instruments[plan.symbol].name}</strong>
          <span>{filledShares(plan)} / {targetShares(plan)} shares simulated-filled</span>
        </div>
        <p>{plan.reason}</p>
        <EvidenceLink factor={plan.factor} symbol={plan.symbol} />
        <div className="table-scroll"><table className={styles.table}>
          <thead><tr><th scope="col">Shares</th><th scope="col">Limit USD</th><th scope="col">Progress</th></tr></thead>
          <tbody>{plan.levels.map((row) => <tr key={row.limit}>
            <td>{row.shares}</td><td>{money(row.limit)}</td>
            <td><StatusBadge tone={row.fill ? "success" : row.triggered ? "warning" : "info"}>{status(row)}</StatusBadge>
              {row.triggered && <small className={styles.fill}>Triggered {row.triggered}</small>}
              {row.fill && <small className={styles.fill}>Filled {row.fill.date} at {money(row.fill.price)}</small>}
            </td>
          </tr>)}</tbody>
        </table></div>
      </article>)}
    </div>
  </GlassPanel>;
}

function Home({ state }: { state: Replay }) {
  const nav = state.points.at(-1)!;
  return <>
    <div className={`metrics-grid ${styles.metrics}`}>
      <MetricCard label="Portfolio NAV" value={money(nav.net_liquidation * 100)} />
      <MetricCard label="Cash" value={money(state.cash)} />
      <MetricCard label="Total P&L" value={money(nav.net_liquidation * 100 - market.capital)} />
    </div>
    <GlassPanel>
      <SectionHeading title="Portfolio history" />
      <NavChart points={state.points} label="Portfolio NAV" description="Simulated NAV and drawdown"
        locale="en" accountScopeId={market.account} reportingHistory replayNow={Date.parse(nav.as_of)} />
    </GlassPanel>
    <Monitor state={state} />
  </>;
}

function Analysis({ state }: { state: Replay }) {
  const [symbol, select] = useState(guided);
  const [descending, sort] = useState(true);
  const [sortColumn, setSortColumn] = useState<"nav" | "eur">("nav");
  const rows = holdings(state).sort((a, b) => (descending ? b.value - a.value : a.value - b.value));
  const nav = Math.round(state.points.at(-1)!.net_liquidation * 100);
  const selectedHolding = rows.find((row) => row.symbol === symbol);
  const cashWeight = state.cash / nav;
  const largest = Math.max(...rows.map((row) => row.value)) / nav;
  const { drawdown } = state.points.reduce(({ peak, drawdown }, point) => {
    const high = Math.max(peak, point.net_liquidation);
    return { peak: high, drawdown: Math.min(drawdown, point.net_liquidation / high - 1) };
  }, { peak: 0, drawdown: 0 });
  const history = market.priceHistory.closes[symbol as keyof typeof market.priceHistory.closes];
  const marks = [...history, ...market.closes.slice(1, state.cursor + 1).map((row) => (row as Record<string, number>)[symbol])];
  const series = [...market.priceHistory.dates, ...market.dates.slice(1, state.cursor + 1)]
    .map((date, i) => ({ date, as_of: `${date}T23:55:00Z`, currency: "USD", net_liquidation: marks[i] / 100,
      cash: null, daily_pnl: null, position_count: 0 })).slice(-60);
  const selectSort = (column: "nav" | "eur") => {
    sort(sortColumn === column ? !descending : true);
    setSortColumn(column);
  };
  return <>
    <GlassPanel>
      <SectionHeading title="Holdings" description="Click an issuer to open its equity detail. EUR uses a fixed synthetic rate of €0.92 per $1." />
      <div className="table-scroll"><table className={styles.table}>
        <thead><tr><th scope="col">Issuer</th><th scope="col">Shares</th>
          <th scope="col" aria-sort={sortColumn === "nav" ? descending ? "descending" : "ascending" : "none"}>
            <button className={styles.textButton} onClick={() => selectSort("nav")}>NAV % {sortColumn === "nav" && (descending ? "↓" : "↑")}</button>
          </th>
          <th scope="col" aria-sort={sortColumn === "eur" ? descending ? "descending" : "ascending" : "none"}>
            <button className={styles.textButton} onClick={() => selectSort("eur")}>Value EUR {sortColumn === "eur" && (descending ? "↓" : "↑")}</button>
          </th>
        </tr></thead>
        <tbody>{rows.map((row) => <tr key={row.symbol} data-change={row.symbol === symbol ? "selected" : undefined}>
          <td><a href="#equity-detail" onClick={() => select(row.symbol)}>{instruments[row.symbol].name}</a></td>
          <td>{row.shares}</td><td>{pct(row.value / nav)}</td><td>{money(row.value * market.eurPerUsd, "EUR")}</td>
        </tr>)}</tbody>
      </table></div>
    </GlassPanel>
    <GlassPanel>
      <SectionHeading title="Portfolio risk" description="From the simulated ledger and closing prices." />
      <div className={`metrics-grid ${styles.metrics}`}>
        <MetricCard label="Maximum drawdown" value={pct(drawdown)} />
        <MetricCard label="Largest equity weight" value={pct(largest)} />
        <MetricCard label="Cash weight" value={pct(cashWeight)} />
      </div>
    </GlassPanel>
    <GlassPanel>
      <div id="equity-detail" className={styles.anchor}>
        <SectionHeading title="Equity detail" />
        <label className={styles.field}>Fictional issuer
          <select value={symbol} onChange={(event) => select(event.target.value)}>
            {market.instruments.map((item) => <option key={item.symbol} value={item.symbol}>{item.name}</option>)}
          </select>
        </label>
        <p>{symbol} · {instruments[symbol].sector} · {money(closeAt(state, symbol))} per share</p>
        {selectedHolding && <p>{selectedHolding.shares} held · Market value {money(selectedHolding.value)}
          {" · "}Unrealized P&L {money(selectedHolding.pnl)}</p>}
        <PriceSeriesChart points={series} label="Synthetic close" description="Last 60 fictional closes" locale="en" priceSeries />
        <Link className="primary-button" href={`/plan?instrument=${symbol}`}>Draft plan for this issuer</Link>
      </div>
    </GlassPanel>
  </>;
}

function Planner({ state, issuer, factor }: { state: Replay; issuer: string; factor?: string }) {
  const [symbol, select] = useState(issuer);
  const [reviewed, showReview] = useState<Plan | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  useEffect(() => {
    if (reviewed) {
      const panel = document.getElementById("review-staged-plan");
      panel?.scrollIntoView({ block: "start", behavior: "instant" });
      panel?.focus({ preventScroll: true });
    }
  }, [reviewed]);
  const starting = initialDraft(state, symbol, factor);
  const draft = state.drafts[symbol] ?? starting;
  const held = state.positions.some((row) => row.symbol === symbol);
  const available = state.cash - remainingCost(state.plans);
  const amend = (next: Draft) => {
    showReview(null);
    setError("");
    setNotice("");
    updateReplay((latest) => ({ ...latest, drafts: { ...latest.drafts, [symbol]: next } }));
  };
  function check(confirm: boolean) {
    const result = review(state, symbol, draft);
    if (typeof result === "string") {
      setError(result);
      showReview(null);
      return;
    }
    if (confirm) {
      updateReplay((latest) => {
        const drafts = { ...latest.drafts };
        delete drafts[symbol];
        return { ...latest, drafts, plans: [...latest.plans, result] };
      });
      showReview(null);
      setNotice(`Added ${instruments[symbol].name} to historical replay.`);
    } else {
      updateReplay((latest) => ({ ...latest, drafts: { ...latest.drafts, [symbol]: draft } }));
      showReview(result);
    }
    setError("");
  }
  return <>
    <GlassPanel>
      <SectionHeading title="Per-stock plan" description="Draft two staged buy limits in USD per share. Changes apply to this browser tab." />
      <label className={styles.field}>Fictional issuer
        <select value={symbol} onChange={(event) => {
          select(event.target.value); showReview(null); setError(""); setNotice("");
        }}>
          {market.instruments.map((item) => <option value={item.symbol} key={item.symbol}>{item.name}</option>)}
        </select>
      </label>
      <label className={styles.field}>Attached Research result
        <select value={draft.factor} onChange={(event) => amend({ ...draft, factor: event.target.value })}>
          {market.factors.map((item) => <option value={item.id} key={item.id}>{item.label}</option>)}
        </select>
      </label>
      <EvidenceLink factor={draft.factor} symbol={symbol} />
      {factor && factor !== draft.factor && <button className="secondary-button"
        onClick={() => amend({ ...draft, factor })}>Attach linked {evidence[factor].label} result</button>}
      <label className={styles.field}>Research reason
        <textarea rows={3} maxLength={500} value={draft.reason} onChange={(event) => amend({ ...draft, reason: event.target.value })} />
      </label>
      <div className="table-scroll"><table className={styles.table}>
        <thead><tr><th scope="col">Stage</th><th scope="col">Shares</th><th scope="col">Limit USD</th></tr></thead>
        <tbody>{([0, 1] as const).map((i) => {
          const changed = draft.shares[i] !== "10" || draft.limits[i] !== draft.originalLimits[i];
          return <tr key={i} data-change={changed ? "changed" : !held ? "new" : undefined}>
            <th scope="row">Level {i + 1}{(!held || changed) && <small className={styles.fill}>{changed ? "Changed" : "New holding"}</small>}</th>
            <td><input aria-label={`Level ${i + 1} shares`} inputMode="numeric" value={draft.shares[i]} onChange={(event) => {
              const shares: Draft["shares"] = [...draft.shares]; shares[i] = event.target.value; amend({ ...draft, shares });
            }} /></td>
            <td><input aria-label={`Level ${i + 1} limit USD`} inputMode="decimal" value={draft.limits[i]} onChange={(event) => {
              const limits: Draft["limits"] = [...draft.limits]; limits[i] = event.target.value; amend({ ...draft, limits });
            }} /></td>
          </tr>;
        })}</tbody>
      </table></div>
      <p>Available after existing plan reserves <strong>{money(available)}</strong></p>
      <button className="primary-button" onClick={() => check(false)}>Review simulation plan</button>
      {error && <p className={styles.error} role="alert">{error}</p>}
      {notice && <p role="status">{notice} <Link href="/">View Home monitoring</Link></p>}
    </GlassPanel>
    {reviewed && <GlassPanel id="review-staged-plan" tabIndex={-1} className={styles.anchor}>
      <SectionHeading title="Review staged plan" description={instruments[reviewed.symbol].name} />
      <p>{reviewed.reason}</p>
      <ul>{reviewed.levels.map((row) => <li key={row.limit}>{row.shares} shares at {money(row.limit)} USD or lower</li>)}</ul>
      <div className={`${styles.summary} ${styles.metrics}`}>
        <MetricCard label="Additional shares" value={String(targetShares(reviewed))} />
        <MetricCard label="Maximum spend" value={money(remainingCost([reviewed]))} />
        <MetricCard label="Unreserved cash after plan" value={money(available - remainingCost([reviewed]))} />
      </div>
      <p>A close at or below a limit triggers that level. A later qualifying close can fill it at the simulated close, subject to cash. Replay fills use zero fees and slippage.</p>
      <div className={styles.actions}>
        <button className="primary-button" onClick={() => check(true)}>Confirm for historical replay</button>
        <button className="secondary-button" onClick={() => showReview(null)}>Keep editing</button>
      </div>
    </GlassPanel>}
    <Monitor state={state} />
  </>;
}

export function Operations({ section, instrument, attachedFactor, invalidHandoff }: {
  section: "home" | "analysis" | "plan"; instrument?: string; attachedFactor?: string; invalidHandoff?: boolean;
}) {
  const state = useReplay();
  const [revision, changeRevision] = useState(0);
  const symbol = instrument && Object.hasOwn(instruments, instrument) ? instrument : guided;
  const atEnd = state.cursor === market.dates.length - 1;
  return <div className={styles.stack}>
    <SectionHeading eyebrow={disclosure} title={market.account}
      description={`Fictional account · Historical replay · ${dateAt(state)}`}
      aside={<div className={styles.actions}>
        <button className="primary-button" onClick={() => updateReplay(advance)} disabled={atEnd}>Advance one session</button>
        <button className="secondary-button" onClick={() => { updateReplay(fresh); changeRevision((value) => value + 1); }}>Reset demo</button>
      </div>} />
    {invalidHandoff && <p role="alert" className={styles.error}>This research reference is unavailable. Select an issuer and evidence below.</p>}
    {atEnd && <p role="status">End of the fictional price series. Reset to replay from the start.</p>}
    {section === "home" && <Home state={state} />}
    {section === "analysis" && <Analysis key={revision} state={state} />}
    {section === "plan" && <Planner key={`${symbol}:${attachedFactor}:${revision}`} state={state} issuer={symbol} factor={attachedFactor} />}
  </div>;
}
