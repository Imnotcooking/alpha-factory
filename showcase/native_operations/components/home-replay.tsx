"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { NavChart } from "./nav-chart";
import { GlassPanel, SectionHeading } from "./primitives";
import { ReplayJournalEntry } from "./records-pages";
import { journalDayHref } from "@/lib/journal-markers";
import { dateAt, market, type Replay } from "@/lib/operations-replay";
import styles from "./home-replay.module.css";

const monthLabel = new Intl.DateTimeFormat("en", { month: "long", year: "numeric", timeZone: "UTC" });
const dayLabel = new Intl.DateTimeFormat("en", { dateStyle: "long", timeZone: "UTC" });
const weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const dateObject = (day: string) => new Date(`${day}T12:00:00Z`);
const dateKey = (date: Date) => date.toISOString().slice(0, 10);

function shiftMonth(month: string, direction: number) {
  const date = dateObject(`${month}-01`);
  date.setUTCMonth(date.getUTCMonth() + direction);
  return dateKey(date).slice(0, 7);
}

function monthDays(month: string) {
  const date = dateObject(`${month}-01`);
  const blanks = (date.getUTCDay() + 6) % 7;
  const days: string[] = [];
  while (dateKey(date).startsWith(month)) {
    days.push(dateKey(date));
    date.setUTCDate(date.getUTCDate() + 1);
  }
  return { blanks, days };
}

export function HomeReplay({ state }: { state: Replay }) {
  const latest = dateAt(state);
  const earliest = state.points[0].date;
  const [viewedMonth, setMonth] = useState<string | null>(null);
  const month = viewedMonth !== null && viewedMonth >= earliest.slice(0, 7) && viewedMonth <= latest.slice(0, 7)
    ? viewedMonth : latest.slice(0, 7);
  const [pickedDate, setPickedDate] = useState<string | null>(null);
  const available = useMemo(() => new Set(state.points.map(point => point.date)), [state.points]);
  const journalDates = useMemo(() => Object.entries(state.notes ?? {})
    .filter(([date, note]) => available.has(date) && note.trim().length > 0).map(([date]) => date).sort(),
  [state.notes, available]);
  const saved = new Set(journalDates);
  const selected = pickedDate && available.has(pickedDate) ? pickedDate : null;
  const [focusDate, setFocusDate] = useState<string | null>(null);
  const region = useRef<HTMLElement>(null);
  const entryHeading = useRef<HTMLHeadingElement>(null);
  const pendingFocus = useRef<string | null>(null);
  const { blanks, days } = monthDays(month);
  const focusable = days.filter(day => available.has(day));
  const activeDay = focusDate && focusable.includes(focusDate) ? focusDate
    : focusable.includes(latest) ? latest : focusable[0];
  const savedIndex = selected ? journalDates.indexOf(selected) : -1;
  const nav = state.points.at(-1)!;

  useEffect(() => {
    if (selected) entryHeading.current?.focus();
    if (!selected && pendingFocus.current) {
      const button = region.current?.querySelector<HTMLButtonElement>(`[data-home-journal-date="${pendingFocus.current}"]`);
      if (button) {
        button.focus();
        pendingFocus.current = null;
      }
    }
  }, [selected, month, focusDate]);

  function openDate(day: string) {
    if (!available.has(day)) return;
    setMonth(day.slice(0, 7));
    setPickedDate(day);
  }

  function closeEntry() {
    setPickedDate(null);
    if (selected) {
      setFocusDate(selected);
      pendingFocus.current = selected;
    }
  }

  function moveFocus(event: KeyboardEvent<HTMLButtonElement>, day: string) {
    const date = dateObject(day);
    const weekDay = (date.getUTCDay() + 6) % 7;
    const steps: Record<string, number> = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -7, ArrowDown: 7, Home: -weekDay, End: 6 - weekDay };
    const offset = steps[event.key];
    if (offset === undefined) return;
    event.preventDefault();
    if (offset === 0) return;
    date.setUTCDate(date.getUTCDate() + offset);
    const direction = event.key === 'Home' ? 1 : event.key === 'End' ? -1 : offset < 0 ? -1 : 1;
    let next = dateKey(date);
    while (next >= earliest && next <= latest && !available.has(next)) {
      date.setUTCDate(date.getUTCDate() + direction);
      next = dateKey(date);
    }
    if (!available.has(next) || next === day) return;
    pendingFocus.current = next;
    setFocusDate(next);
    setMonth(next.slice(0, 7));
  }

  return <GlassPanel>
    <SectionHeading title="Portfolio history and journal" />
    <div className={styles.replayLayout}>
      <NavChart points={state.points} label="Portfolio NAV" description="Simulated NAV and drawdown" locale="en"
        accountScopeId={market.account} reportingHistory compact homeDashboard replayNow={Date.parse(nav.as_of)}
        journalDates={journalDates} onJournalOpen={openDate} />
      <aside ref={region} className={`${styles.calendar} ${styles.journalPanel}`} aria-label="Journal calendar">
        {selected ? <section className={styles.preview} aria-label="Home journal entry" data-home-journal-preview={selected}>
          <div className={styles.previewNav}>
            <button type="button" onClick={closeEntry}>← Calendar</button>
            <div>
              <button type="button" aria-label="Previous saved journal entry" disabled={savedIndex <= 0}
                onClick={() => openDate(journalDates[savedIndex - 1])}>←</button>
              <button type="button" aria-label="Next saved journal entry"
                disabled={savedIndex < 0 || savedIndex >= journalDates.length - 1}
                onClick={() => openDate(journalDates[savedIndex + 1])}>→</button>
            </div>
          </div>
          <p className={styles.eyebrow}>Daily journal</p>
          <h3 ref={entryHeading} tabIndex={-1}>{dayLabel.format(dateObject(selected))}</h3>
          <ReplayJournalEntry state={state} day={selected} />
          <div className={styles.previewActions}><Link href={journalDayHref(selected)}>Open full journal</Link></div>
        </section> : <>
          <div className={styles.heading}>
            <div><p className={styles.eyebrow}>Replay sessions</p><h3>Daily journal</h3></div>
            <Link href={journalDayHref(latest)} className={styles.open}>Open journal</Link>
          </div>
          <div className={styles.month}>
            <button type="button" aria-label="Previous journal month" disabled={month === earliest.slice(0, 7)}
              onClick={() => setMonth(shiftMonth(month, -1))}>←</button>
            <strong aria-live="polite">{monthLabel.format(dateObject(`${month}-01`))}</strong>
            <button type="button" aria-label="Next journal month" disabled={month === latest.slice(0, 7)}
              onClick={() => setMonth(shiftMonth(month, 1))}>→</button>
          </div>
          <div className={styles.grid}>
            {weekdays.map(day => <span className={styles.weekday} key={day}>{day}</span>)}
            {Array.from({ length: blanks }, (_, i) => <span key={`blank-${i}`} />)}
            {days.map(day => <button key={day} type="button" disabled={!available.has(day)} data-home-journal-date={day}
              tabIndex={day === activeDay ? 0 : -1} aria-current={day === latest ? "date" : undefined}
              aria-label={`${dayLabel.format(dateObject(day))}${saved.has(day) ? " · saved note" : ""}${day === latest ? " · current replay session" : ""}`}
              className={`${styles.day} ${saved.has(day) ? styles.occupied : ""} ${day === latest ? styles.today : ""}`}
              onFocus={() => setFocusDate(day)} onKeyDown={event => moveFocus(event, day)} onClick={() => openDate(day)}>
              <span>{Number(day.slice(-2))}</span>{saved.has(day) && <span className={styles.dot} aria-hidden="true">●</span>}
            </button>)}
          </div>
          <div className={styles.footer}><span>● Saved note</span><span>Underline: replay session</span></div>
          <p className={styles.hint}>Choose a replay date to edit your note here.</p>
        </>}
      </aside>
    </div>
    <Link href="/calendar" className={styles.activityLink}>Calendar &amp; Activity →</Link>
  </GlassPanel>;
}
