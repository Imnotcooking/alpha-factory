"use client";

import { useState } from "react";
import { MetricCard, SectionHeading } from "./primitives";
import { Table } from "./portfolio-table";
import { percent, usd } from "@/lib/analytics";
import { calculate, fields, names, type Baseline, type CaseName, type Field } from "@/lib/valuation";
import { replayCases, financialBasisLabels, type FinancialBasis } from "@/lib/company-replay";
import styles from "./valuation-scenarios.module.css";
import layout from "./portfolio-pages.module.css";

const bn = (value: number) => (value / 1e9).toFixed(2);
const fieldKeys = Object.keys(fields) as Field[];
type Draft = Partial<Record<string, Partial<Record<Field,string>>>>;

export function ReplayValuation({ baseline, basis }: { baseline: Baseline; basis: FinancialBasis }) {
  const [active, setActive] = useState<CaseName>("base");
  const [draft, setDraft] = useState<Draft>({});
  const draftKey = `${basis}:${active}`;
  const initial = replayCases(baseline)[active];
  const chosen = {...initial};
  for (const field of fieldKeys) {
    const text = draft[draftKey]?.[field];
    if (text !== undefined) chosen[field] = text.trim() === "" ? NaN : Number(text);
  }
  const result = calculate(baseline, chosen);
  const growths = [-1,-.5,0,.5,1].map(x => chosen.terminal + x);
  const rates = [-1,-.5,0,.5,1].map(x => chosen.wacc + x);
  return <section id="valuation-scenarios" className={styles.panel}>
    <SectionHeading title="Fictional DCF scenarios" description="Five-year industrial FCFF with period-end discounting. Assumption edits are kept separately for each forecast basis while this company page is open." />
    <details className={styles.card}><summary>Model baseline and synthetic inputs</summary>
      <p>{financialBasisLabels[basis]} baseline through {baseline.period_end}, using statements published by {baseline.filed}. Shares are from the baseline period-end statement.</p>
      {basis === "annual" ? <p>The model grows the latest complete fiscal year's sales over five full forecast years, discounted to that fiscal year-end.</p>
        : <p>The next four fiscal quarters use {basis === "quarterly" ? "the latest reported quarter's sales repeated at a flat seasonal baseline" : "the matching fiscal quarters from the trailing twelve months"}. The first forecast quarter is prorated from the replay date and the next four full years follow.</p>}
      <p>The bridge assumes debt at 16% and cash at 8% of synthetic assets, with 21% effective tax. Initial operating margin derives from baseline earnings and assumed interest, with a 12–65% bound for starter scenarios. Capex and depreciation assumptions seed the reinvestment forecast.</p>
      <dl className={styles.facts}>
        <div><dt>Annual sales basis · USD bn</dt><dd>{bn(baseline.revenue)}</dd></div>
        <div><dt>Assumed debt · USD bn</dt><dd>{bn(baseline.debt)}</dd></div>
        <div><dt>Assumed cash · USD bn</dt><dd>{bn(baseline.cash)}</dd></div>
        <div><dt>Diluted share proxy · millions</dt><dd>{(baseline.diluted/1e6).toFixed(2)}</dd></div>
      </dl>
    </details>
    <div className={layout.controls}><label>Scenario <select value={active} onChange={event => setActive(event.target.value as CaseName)}>
      {names.map(name => <option value={name} key={name}>{name}</option>)}</select></label>
      <button type="button" className="secondary-button" onClick={() => setDraft({...draft,[draftKey]:{}})}>Reset scenario assumptions</button></div>
    <div className={`${layout.controls} ${styles.card}`}>{fieldKeys.map(field => <label key={field}>{fields[field].label} %
      <input className={layout.field} type="number" min={fields[field].min} max={fields[field].max} step=".5"
        value={draft[draftKey]?.[field] ?? initial[field]} onChange={event => {
          const value = event.target.value;
          setDraft(previous => ({...previous,[draftKey]:{...previous[draftKey],[field]:value}}));
        }} /></label>)}</div>
    {"error" in result ? <p role="alert">{result.error}</p> : <>
      <MetricCard label="Scenario value per share" value={usd(result.perShare * 100)} />
      <details className={styles.card}><summary>Forecast cash flows and valuation bridge</summary>
        <Table><thead><tr>{["Fiscal period","Revenue USD bn","Operating profit","Net reinvestment","Full-period FCFF","FCFF after valuation date","Present value"].map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead>
          <tbody>{result.rows.map(row => <tr key={row.period}><th scope="row">{row.period}</th>{[row.revenue,row.ebit,row.reinvestment,row.fcff,row.remaining,row.pv].map((value,i) => <td key={i}>{bn(value)}</td>)}</tr>)}</tbody></Table>
        <dl className={styles.facts}>{[["Forecast PV",result.forecastPv],["Terminal PV",result.terminalPv],["Enterprise value",result.enterprise],
          ["Net debt",result.netDebt],["Equity value",result.equity]].map(([label,value]) => <div key={label}><dt>{label} · USD bn</dt><dd>{bn(Number(value))}</dd></div>)}
          <div><dt>Terminal share of enterprise value</dt><dd>{percent(result.terminalShare)}</dd></div></dl>
      </details>
      <details className={styles.card}><summary>WACC × terminal growth sensitivity</summary>
        <Table><thead><tr><th scope="col">USD per share</th>{growths.map(growth => <th scope="col" key={growth}>{growth.toFixed(1)}%</th>)}</tr></thead>
          <tbody>{rates.map(rate => <tr key={rate}><th scope="row">{rate.toFixed(1)}% WACC</th>{growths.map(growth => {
            const value = calculate(baseline,{...chosen,wacc:rate,terminal:growth});
            return <td key={growth}>{"error" in value ? "—" : usd(value.perShare * 100)}</td>;
          })}</tr>)}</tbody></Table>
      </details>
    </>}
  </section>;
}
