"use client";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";
import { GlassPanel, SectionHeading } from "./primitives";
import { PageSection, Table, companyUrl, routes } from "./portfolio-pages";
import { activity, usd } from "@/lib/analytics";
import { dateAt, disclosure, instruments, market, evidence, type Replay } from "@/lib/operations-replay";
import { events, nextEvents, watchlist } from "@/lib/replay-records";
import { updateReplay, useReplay } from "@/lib/replay-session";
import styles from "./portfolio-pages.module.css";

export function EventList({ rows }: { rows: ReturnType<typeof events> }) {
  if (!rows.length) return <p>No synthetic filing events in this selection.</p>;
  return <ul className={styles.records}>{rows.map(event => <li key={event.id}>
    <div><Link className={styles.inlineLink} href={companyUrl(event.symbol)}>{event.description}</Link>
      {event.dividend && <small className={styles.dividend}>{usd(event.dividend.centsPerShare)} per share · Ex {event.dividend.exDate} · Pay {event.dividend.payDate}</small>}</div><time>{event.date}</time>
  </li>)}</ul>;
}

function downloadActivity(state: Replay) {
  const lines = [["disclosure", "account", "dataset", "date", "instrument", "cash_movement_usd", "signed_shares", "price_usd", "fee_usd"]];
  const labels = [disclosure, market.account, market.version];
  lines.push([...labels, state.points[0].date, "Opening capital", (market.capital/100).toFixed(2), "", "", ""]);
  for (const row of activity(state)) lines.push([...labels,row.date,row.symbol,((-row.shares * row.price-row.fee)/100).toFixed(2),
    String(row.shares),(row.price/100).toFixed(2),(row.fee/100).toFixed(2)]);
  const csv = lines.map(row => row.map(value => `"${value.replaceAll('"','""')}"`).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `SIMULATED-${market.account}-activity.csv`;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function CalendarPage() {
  const state = useReplay();
  const [scope, filter] = useState("held");
  const [timing, setTiming] = useState("upcoming");
  const symbols = scope === "held" ? state.positions.map(row => row.symbol) : watchlist(state);
  const listed = timing === "upcoming" ? nextEvents(state,symbols) : events(symbols).filter(event => event.date < dateAt(state));
  const trades = activity(state);
  return <PageSection title="Calendar & Activity" back="/" detail="Filing dates and portfolio movements from the fictional replay.">
    <SectionHeading title="Company calendar" />
    <div className={styles.controls}><label>Issuer filter <select value={scope} onChange={event => filter(event.target.value)}>
      <option value="held">Holdings</option><option value="watchlist">Watchlist</option></select></label>
      <label>Event timing <select value={timing} onChange={event => setTiming(event.target.value)}>
      <option value="upcoming">Upcoming from replay date</option><option value="past">Past filings</option></select></label></div>
    <EventList rows={listed} />
    <p className={styles.method}>Illustrative dividends are scheduled after the replay ends. They do not enter the ledger or the price-only benchmark.</p>
    <hr className={styles.rule}/><SectionHeading title="Ledger activity" description={`Opening cash contribution ${usd(market.capital)} on ${state.points[0].date}`} />
    <Table><thead><tr><th scope="col">Session</th><th scope="col">Issuer</th><th scope="col">Signed shares</th><th scope="col">Price USD</th><th scope="col">Fee USD</th><th scope="col">Cash movement USD</th></tr></thead>
      <tbody>{trades.map((row,i) => <tr key={`${row.date}-${row.symbol}-${i}`}><td>{row.date}</td><th scope="row"><Link href={companyUrl(row.symbol)}>{instruments[row.symbol].name}</Link></th>
        <td>{row.shares}</td><td>{usd(row.price)}</td><td>{usd(row.fee)}</td><td>{usd(-row.shares * row.price - row.fee)}</td></tr>)}</tbody></Table>
    <button className="secondary-button" onClick={() => downloadActivity(state)}>Download simulated ledger CSV</button>
  </PageSection>;
}

export function JournalPage() {
  const state = useReplay();
  const query = useSearchParams();
  const router = useRouter();
  const selected = query.get("date");
  const day = state.points.some(row => row.date === selected) ? selected! : dateAt(state);
  const linkedPlans = state.plans.filter(plan => plan.levels.some(level => level.fill?.date === day));
  const notes = state.notes ?? {};
  const trades = activity(state).filter(row => row.date === day);
  return <PageSection title="Portfolio Journal" back="/" detail="Pick a replay session. Notes survive reload in this tab and are cleared by Reset demo on Home or Plans.">
    <label className={styles.controls}>Replay date <select value={day} onChange={event => router.replace(`${routes.journal}?date=${event.target.value}`, { scroll: false })}>
      {[...state.points].reverse().map(row => <option key={row.date}>{row.date}</option>)}</select></label>
    <SectionHeading title={`Entry · ${day}`} />
    {trades.length ? <ul className={styles.records}>{trades.map((row,i) => <li key={i}>
      <Link className={styles.inlineLink} href={companyUrl(row.symbol)}>{instruments[row.symbol].name}</Link>
      <span>{Math.abs(row.shares)} shares {row.shares > 0 ? "bought" : "sold"} at {usd(row.price)}</span>
    </li>)}</ul> : <p>No fills on this replay session.</p>}
    {linkedPlans.length > 0 && <ul className={styles.records}>{linkedPlans.map(plan => <li key={plan.id}>
      <Link className={styles.inlineLink} href={companyUrl(plan.symbol)}>{evidence[plan.factor].evidence}</Link>
      <span>{instruments[plan.symbol].name}</span></li>)}</ul>}
    <label className={styles.note}>Visitor note
      <textarea className={styles.field} rows={5} maxLength={1000} value={notes[day] ?? ""} onChange={event => {
        const value = event.target.value;
        updateReplay(latest => ({ ...latest, notes: { ...latest.notes, [day]: value } }));
      }} />
    </label>
    <p className={styles.method}>{(notes[day] ?? "").length}/1000 characters · Saved in this browser tab as you type.</p>
  </PageSection>;
}

export function HomeRecords({ state }: { state: Replay }) {
  const upcoming = nextEvents(state,state.positions.map(row => row.symbol)).slice(0, 3);
  return <div className={styles.cards}>
    <GlassPanel><SectionHeading title="Upcoming filings" /><EventList rows={upcoming} />
      <Link href={routes.calendar} className={styles.inlineLink}>Calendar & Activity →</Link></GlassPanel>
    <GlassPanel><SectionHeading title="Portfolio journal" description={dateAt(state)} />
      <p>{state.notes?.[dateAt(state)] || "Record an observation about the current replay session."}</p>
      <Link href={routes.journal} className={styles.inlineLink}>Open journal →</Link></GlassPanel>
  </div>;
}
