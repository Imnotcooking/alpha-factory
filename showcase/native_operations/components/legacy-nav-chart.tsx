"use client";
import { useEffect, useId, useMemo, useRef, useState, type PointerEvent } from "react";
import type { NavPoint } from "@/lib/api-types";
import { createTranslator, formatMoney, type Locale } from "@/lib/i18n";
import { chartSegments, deriveNavDrawdown, displayRows, nearestObservation } from "@/lib/nav-drawdown";
import { PriceSeriesChart } from "@/components/price-series-chart";
import styles from "./legacy-nav-chart.module.css";

type Props = { points: NavPoint[]; label: string; locale: Locale; description: string; priceSeries?: boolean; accountScopeId?: string };
export function LegacyNavChart(props: Props) {
  if (props.priceSeries) return <PriceSeriesChart {...props} />;
  // Remount selection at an account/window boundary; never carry a cursor across scopes.
  const identity = `${props.accountScopeId}:${props.points[0]?.as_of}:${props.points.at(-1)?.as_of}:${props.points.length}`;
  return <AccountNavChart key={identity} {...props} />;
}
function AccountNavChart({ points, accountScopeId, label, locale, description }: Props) {
  const t = createTranslator(locale), text = (key: string) => t(`navDrawdown.${key}`);
  const model = useMemo(() => deriveNavDrawdown(points, accountScopeId), [points, accountScopeId]);
  const plotted = useMemo(() => displayRows(model.rows), [model.rows]);
  const [selected, setSelected] = useState(Math.max(0, points.length - 1));
  const [width, setWidth] = useState(720); const container = useRef<HTMLDivElement>(null); const id = useId();
  useEffect(() => {
    if (!container.current || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(entries => { const w = Math.round(entries[0].contentRect.width); if (w > 0) setWidth(Math.max(240, w)); });
    observer.observe(container.current); return () => observer.disconnect();
  }, []);
  const date = (ms: number, short = false) => new Intl.DateTimeFormat(locale, { timeZone: "UTC", ...(short ? (model.rows[0]?.source.as_of.slice(0, 10) === model.rows.at(-1)?.source.as_of.slice(0, 10) ? { hour: "2-digit", minute: "2-digit" } as const : { month: "short", day: "numeric" } as const) : { dateStyle: "medium", timeStyle: "short" } as const) }).format(ms);
  const pct = (v: number | null) => v === null ? text("unavailable") : new Intl.NumberFormat(locale, { maximumFractionDigits: 2, minimumFractionDigits: 2 }).format(v) + "%";
  if (!model.rows.length || !model.currency || model.navMin === null || model.navMax === null) return <figure className={`nav-chart ${styles.card}`} aria-label={description}><strong>{label}</strong><p role="status">{text("invalid")}</p></figure>;
  const first = model.rows[0], last = model.rows.at(-1)!, focus = model.rows[Math.min(selected, model.rows.length - 1)];
  const money = (v: number | null) => v === null ? text("unavailable") : formatMoney(v, model.currency!, locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const left = 55, right = width - 15, top = 24, navBottom = 180, ddTop = 226, ddBottom = 302, height = 340;
  const padding = Math.max((model.navMax - model.navMin) * .18, Math.abs(model.navMax) * .01, 1);
  const min = model.navMin - padding, max = model.navMax + padding;
  const x = (ms: number) => left + (ms - first.timestamp) / Math.max(1, last.timestamp - first.timestamp) * (right - left);
  const yNav = (v: number) => top + (max - v) / (max - min) * (navBottom - top);
  const ddMin = Math.min(-1, (model.maximum ?? 0) * 1.1);
  const yDD = (v: number) => ddTop + v / ddMin * (ddBottom - ddTop);
  const navSegments = chartSegments(plotted, "nav"), ddSegments = chartSegments(plotted, "drawdown");
  const navLine = (rows: typeof plotted) => rows.map((r, i) => `${i ? "L" : "M"}${x(r.timestamp)},${yNav(r.nav!)}`).join(" ");
  const ddLine = (rows: typeof plotted) => rows.map((r, i) => `${i ? "L" : "M"}${x(r.timestamp)},${yDD(r.drawdown!)}`).join(" ");
  const pointAt = (event: PointerEvent<SVGSVGElement>) => { const rect = event.currentTarget.getBoundingClientRect(); const local = (event.clientX - rect.left) / rect.width * width; setSelected(nearestObservation(model.rows, (local - left) / (right - left))); };
  const issue = model.issue === "partial" ? text("partial") : model.issue === "nonPositive" ? text("nonPositive") : model.issue === "tooShort" ? text("tooShort") : null;
  return <figure className={`nav-chart ${styles.card}`} aria-label={`${description}. ${text("title")}`} data-account-scope={accountScopeId}>
    <div className={styles.summary}><div><span>{label} · {model.currency}</span><strong>{money(last.nav)}</strong></div><div><span>{text("current")}</span><strong className={styles.drawdown}>{pct(model.current)}</strong></div><div><span>{text("maximum")}</span><strong className={styles.drawdown}>{pct(model.maximum)}</strong></div></div>
    <p className={styles.legend}>{text("legend")}</p>
    <div ref={container} className={styles.plot}>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${description}. ${text("title")}. ${text("window")}: ${date(first.timestamp)} – ${date(last.timestamp)} UTC.`} onPointerMove={pointAt} onPointerDown={pointAt}>
        <title>{`${label}: ${text("nav")} / ${text("title")}`}</title>
        {[min, (min + max) / 2, max].map(v => <g key={v}><line className="chart-gridline" x1={left} x2={right} y1={yNav(v)} y2={yNav(v)}/><text className={styles.axis} x={left - 8} y={yNav(v) + 4} textAnchor="end">{new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 1 }).format(v)}</text></g>)}
        <text className={styles.axis} x={left} y={14}>{model.currency}</text>
        {navSegments.map((rows, i) => <g key={i}><path className="chart-area" d={`${navLine(rows)} L${x(rows.at(-1)!.timestamp)},${navBottom} L${x(rows[0].timestamp)},${navBottom} Z`}/><path className="chart-line" d={navLine(rows)}/></g>)}
        <text className={styles.axis} x={left} y={210}>{text("title")} (%)</text>
        <line className={styles.zero} x1={left} x2={right} y1={ddTop} y2={ddTop}/><text className={styles.axis} x={left - 8} y={ddTop + 4} textAnchor="end">0%</text>
        {model.drawdownAvailable ? <><text className={styles.axis} x={left - 8} y={ddBottom + 4} textAnchor="end">{new Intl.NumberFormat(locale, { maximumFractionDigits: 1 }).format(ddMin)}%</text>{ddSegments.map((rows, i) => <g key={i}><path className={styles.ddArea} d={`${ddLine(rows)} L${x(rows.at(-1)!.timestamp)},${ddTop} L${x(rows[0].timestamp)},${ddTop} Z`}/><path className={styles.ddLine} d={ddLine(rows)}/></g>)}</> : <text className={styles.axis} x={(left + right) / 2} y={(ddTop + ddBottom) / 2} textAnchor="middle">{text("unavailable")}</text>}
        <line className={styles.cursor} x1={x(focus.timestamp)} x2={x(focus.timestamp)} y1={top} y2={ddBottom}/>
        {focus.nav !== null && <circle className="chart-point" cx={x(focus.timestamp)} cy={yNav(focus.nav)} r={4}/>}
        {focus.drawdown !== null && <circle className={styles.ddPoint} cx={x(focus.timestamp)} cy={yDD(focus.drawdown)} r={3.5}/>}
        <text className={styles.axis} x={left} y={height - 12}>{date(first.timestamp, true)}</text><text className={styles.axis} x={right} y={height - 12} textAnchor="end">{date(last.timestamp, true)}</text>
      </svg>
    </div>
    <div className={styles.readout} aria-live="polite" aria-atomic="true"><span>{text("selected")}: {date(focus.timestamp)} UTC</span><strong>{text("nav")}: {money(focus.nav)} · {text("title")}: {pct(focus.drawdown)}</strong></div>
    <label className={styles.sliderLabel} htmlFor={id}>{text("explore")} <span>{selected + 1} / {model.rows.length}</span></label>
    <input id={id} type="range" className={styles.slider} min={0} max={model.rows.length - 1} step={1} value={Math.min(selected, model.rows.length - 1)} onChange={e => setSelected(Number(e.target.value))} aria-valuetext={`${date(focus.timestamp)} UTC; ${text("nav")}: ${money(focus.nav)}; ${text("title")}: ${pct(focus.drawdown)}`} aria-describedby={`${id}-help`}/>
    <figcaption id={`${id}-help`} className={styles.help}><p>{text("instruction")}</p>{issue && <p role="status" className={styles.notice}>{issue}</p>}<p>{text("basis")}</p><details><summary>{text("window")}: {date(first.timestamp)} – {date(last.timestamp)} UTC · {model.validCount} {text("observations")}</summary><p>{text("sampling")}</p></details></figcaption>
  </figure>;
}
