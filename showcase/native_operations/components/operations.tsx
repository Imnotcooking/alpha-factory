"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { GlassPanel, MetricCard, SectionHeading, StatusBadge } from "@/components/primitives";
import { CandidateList } from "./equity-pages";
import { HomeReplay } from "./home-replay";
import { performance, percent } from "@/lib/analytics";
import { PlanComparison, PlanFunding } from "./plan-funding";
import {
  advance, dateAt, disclosure, evidence, filledShares, fresh, initialDraft,
  instruments, market, remainingCost, remainingTrimShares, researchLink, review, status, targetShares, type Draft, type Plan, type PlanSide, type Replay,
} from "@/lib/operations-replay";
import { updateReplay, useReplay } from "@/lib/replay-session";
import styles from "./operations.module.css";
import panelStyles from "./plan-funding.module.css";

const currencies = Object.fromEntries(["USD", "EUR"].map((currency) => [
  currency, new Intl.NumberFormat("en", { style: "currency", currency }),
]));
const money = (cents: number, currency = "USD") => currencies[currency].format(cents / 100);
const guided = market.seedPlan.symbol;

function EvidenceLink({ factor, symbol }: { factor: string; symbol: string }) {
  if (!Object.hasOwn(market.filings, symbol)) return <p className={styles.evidence}>Fictional fund · portfolio context</p>;
  const url = researchLink(process.env.NEXT_PUBLIC_ADMISSIONS_RESEARCH_URL, factor, symbol);
  const baseline = (market.baselineRuns as Record<string, { runId: string; criterionVersion: number }>)[factor];
  return <p className={styles.evidence}>
    {url ? <a href={url}>{evidence[factor].label} · Open Research result</a> : evidence[factor].label}
    <small>{evidence[factor].evidence} · {market.version} · criterion v{baseline.criterionVersion}</small>
    <small>Baseline run {baseline.runId}</small>
  </p>;
}

function Monitor({ state, compact = false }: { state: Replay; compact?: boolean }) {
  return <GlassPanel>
    <SectionHeading title="Plan monitoring" description="Simulated closing-price replay" />
    <div className={styles.stack}>
      {(compact ? state.plans.slice(-2) : state.plans).map((plan) => <article className={styles.plan} key={plan.id}>
        <div className={styles.between}>
          <strong>{instruments[plan.symbol].name} · {plan.side === "trim" ? "Trim" : "Add"}</strong>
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
    {compact && <Link href="/plan">Open Plans &amp; Goals →</Link>}
  </GlassPanel>;
}

function Home({ state }: { state: Replay }) {
  const nav = state.points.at(-1)!;
  const stats = performance(state);
  const peak = Math.max(...state.points.map(point => point.net_liquidation));
  return <>
    <div className={`metrics-grid ${styles.homeMetrics} ${panelStyles.homeFive}`}>
      <MetricCard label="Portfolio NAV" value={money(nav.net_liquidation * 100)} />
      <MetricCard label="Cash" value={money(state.cash)} />
      <MetricCard label="Matched USD return" value={percent(stats.total)} />
      <MetricCard label="Current drawdown" value={percent(peak > 0 ? nav.net_liquidation / peak - 1 : null)} />
      <MetricCard label="Max drawdown" value={percent(stats.drawdown)} />
    </div>
    <HomeReplay state={state} />
    <GlassPanel><SectionHeading title="Top five research candidates" description="Fictional 12–1 momentum criterion" />
      <CandidateList /><Link href="/analysis/equity">Open Equity Research →</Link></GlassPanel>
    <Monitor state={state} compact />
  </>;
}

function Planner({ state, issuer, factor }: { state: Replay; issuer: string; factor?: string }) {
  const [symbol, select] = useState(issuer);
  const [side, setSide] = useState<PlanSide>("add");
  const [reviewed, showReview] = useState<Plan | null>(null);
  const [reviewDate, setReviewDate] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  useEffect(() => {
    if (reviewed) {
      const panel = document.getElementById("review-staged-plan");
      panel?.scrollIntoView({ block: "start", behavior: "instant" });
      panel?.focus({ preventScroll: true });
    }
  }, [reviewed]);
  const starting = initialDraft(state, symbol, factor, side);
  const draftKey = side === "add" ? symbol : `${symbol}:trim`;
  const draft: Draft = { ...(state.drafts[draftKey] ?? starting), side };
  const held = state.positions.find((row) => row.symbol === symbol)?.shares ?? 0;
  const trimmable = Math.max(0, held - remainingTrimShares(state.plans,symbol));
  const available = state.cash - remainingCost(state.plans);
  const estimate = review(state, symbol, draft);
  const opposite = side === "trim" ? "add" : "trim";
  const oppositeKey = opposite === "add" ? symbol : `${symbol}:trim`;
  const alternate = review(state,symbol,{ ...(state.drafts[oppositeKey] ?? initialDraft(state,symbol,factor,opposite)), side:opposite });
  const staleReview = reviewed !== null && reviewDate !== dateAt(state);
  const clearReview = () => {
    showReview(null);
    setError("");
    setNotice("");
  };
  const amend = (next: Draft) => {
    clearReview();
    updateReplay((latest) => ({ ...latest, drafts: { ...latest.drafts, [draftKey]: next } }));
  };
  function check(confirm: boolean) {
    if (confirm && staleReview) return;
    const result = estimate;
    if (typeof result === "string") {
      setError(result);
      showReview(null);
      return;
    }
    if (confirm) {
      updateReplay((latest) => {
        const drafts = { ...latest.drafts };
        delete drafts[draftKey];
        return { ...latest, drafts, plans: [...latest.plans, result] };
      });
      showReview(null);
      setNotice(`${side === "trim" ? "Trim" : "Add"} plan for ${instruments[symbol].name} confirmed for historical replay.`);
    } else {
      updateReplay((latest) => ({ ...latest, drafts: { ...latest.drafts, [draftKey]: draft } }));
      showReview(result);
      setReviewDate(dateAt(state));
    }
    setError("");
  }
  return <>
    <GlassPanel>
      <SectionHeading title="Per-stock plan" description="Compare staged adds and trims before confirming the draft for this replay. Drafts stay in this browser tab." />
      <div className={styles.actions} role="group" aria-label="Plan direction">
        <button type="button" className={side === "add" ? "primary-button" : "secondary-button"}
          aria-pressed={side === "add"} onClick={() => { setSide("add"); clearReview(); }}>Add shares</button>
        <button type="button" className={side === "trim" ? "primary-button" : "secondary-button"} disabled={held < 2}
          aria-pressed={side === "trim"} onClick={() => { setSide("trim"); clearReview(); }}>Trim shares</button>
      </div>
      {side === "trim" && <p>{trimmable} held shares available after existing trims. Trim proceeds enter cash only on replay fill.</p>}
      <label className={styles.field}>Fictional issuer
        <select value={symbol} onChange={(event) => {
          select(event.target.value);
          if ((state.positions.find(position => position.symbol === event.target.value)?.shares ?? 0) < 2) setSide("add");
          clearReview();
        }}>
          {market.instruments.filter(item => Object.hasOwn(market.filings,item.symbol)).map((item) => <option value={item.symbol} key={item.symbol}>{item.name}</option>)}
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
          const changed = draft.shares[i] !== starting.shares[i] || draft.limits[i] !== draft.originalLimits[i];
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
      <PlanFunding state={state} plan={typeof estimate === "string" ? null : estimate} />
      {typeof estimate !== "string" && <PlanComparison state={state} plan={estimate}
        alternative={typeof alternate === "string" ? null : alternate}
        alternativeIsDraft={Boolean(state.drafts[oppositeKey])} />}
      <button className="primary-button" onClick={() => check(false)}>Review simulation plan</button>
      {error && <p className={styles.error} role="alert">{error}</p>}
      {notice && <p role="status">{notice} <Link href="/">View Home monitoring</Link></p>}
    </GlassPanel>
    {reviewed && <GlassPanel id="review-staged-plan" tabIndex={-1} className={styles.anchor}>
      <SectionHeading title="Review staged plan" description={instruments[reviewed.symbol].name} />
      <p>{reviewed.reason}</p>
      <ul>{reviewed.levels.map((row) => <li key={row.limit}>{row.shares} shares at {money(row.limit)} USD or {reviewed.side === "trim" ? "higher" : "lower"}</li>)}</ul>
      <div className={`${styles.summary} ${styles.metrics}`}>
        <MetricCard label={reviewed.side === "trim" ? "Shares to trim" : "Additional shares"} value={String(targetShares(reviewed))} />
        <MetricCard label={reviewed.side === "trim" ? "Minimum gross proceeds" : "Maximum spend"}
          value={money(reviewed.levels.reduce((sum,level) => sum + level.shares * level.limit,0))} />
        <MetricCard label="Unreserved cash after plan" value={money(available - remainingCost([reviewed]))} />
      </div>
      <p>A close at or {reviewed.side === "trim" ? "above" : "below"} the limit triggers the level. A later qualifying close fills it at the simulated close,
        subject to {reviewed.side === "trim" ? "held and reserved shares" : "cash"}. Replay fills use zero fees and slippage.</p>
      {staleReview && <p role="status">The replay session changed. Review the draft again to confirm using the new cash and holdings.</p>}
      <div className={styles.actions}>
        <button className="primary-button" disabled={staleReview} onClick={() => check(true)}>Confirm for historical replay</button>
        <button className="secondary-button" onClick={() => showReview(null)}>Keep editing</button>
      </div>
    </GlassPanel>}
    <Monitor state={state} />
  </>;
}

export function Operations({ section, instrument, attachedFactor, invalidHandoff }: {
  section: "home" | "plan"; instrument?: string; attachedFactor?: string; invalidHandoff?: boolean;
}) {
  const state = useReplay();
  const [revision, changeRevision] = useState(0);
  const symbol = instrument && Object.hasOwn(market.filings, instrument) ? instrument : guided;
  const atEnd = state.cursor === market.dates.length - 1;
  return <div className={`${styles.stack} ${panelStyles.opsStack}`}>
    <SectionHeading eyebrow={disclosure} title={market.account}
      description={`Fictional account · Historical replay · ${dateAt(state)}`}
      aside={<div className={styles.actions}>
        <button className="primary-button" onClick={() => updateReplay(advance)} disabled={atEnd}>Advance one session</button>
        <button className="secondary-button" onClick={() => { updateReplay(fresh); changeRevision((value) => value + 1); }}>Reset demo</button>
      </div>} />
    {invalidHandoff && <p role="alert" className={styles.error}>This research reference is unavailable. Select an issuer and evidence below.</p>}
    {atEnd && <p role="status">End of the fictional price series. Reset to replay from the start.</p>}
    {section === "home" && <Home state={state} />}
    {section === "plan" && <Planner key={`${symbol}:${attachedFactor}:${revision}`} state={state} issuer={symbol} factor={attachedFactor} />}
  </div>;
}
