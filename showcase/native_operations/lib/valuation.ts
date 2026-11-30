export const model = 'industrial-fcff-v1';
export const ttmModel = 'industrial-fcff-ttm-v2';
export const names = ['bear', 'base', 'bull'] as const;
export type CaseName = typeof names[number];
export const fields = {
  growth: {label: 'Annual revenue growth', min: -50, max: 100},
  margin: {label: 'Operating margin', min: -50, max: 80},
  reinvestment: {label: 'Net reinvestment / sales', min: 0, max: 50},
  wacc: {label: 'Nominal WACC', min: 2, max: 35},
  terminal: {label: 'Terminal growth', min: -2, max: 5},
} as const;
export type Field = keyof typeof fields;
export type Forecast = Record<Field, number> & {rationale: string; guidance_override?: number | null};
export type Cases = Record<CaseName, Forecast>;
export type Baseline = {
  id: string; ticker: string; model: string; currency: 'USD'; units: string; share_basis: string;
  contract: Record<string, unknown>; year: number; period_end: string; filed: string; refreshed_at?: string;
  revenue: number; ebit: number; pretax: number; tax: number; operating_cash: number; capex: number;
  da: number; cash: number; short_investments: number; restricted_investments: number; other_financing: number | null; long_investments: number | null; debt: number; diluted: number;
  quarters?: {year: number; quarter: number; end: string; revenue: number; url: string}[];
  forecast_quarter_ends?: string[];
  valuation_date?: string; financial_published_at?: string;
  market?: {amount: number; session: string; timestamp: string | null; observed_at?: string; source: string} | null;
  book?: {per_share: number; equity: number; shares: number; period_end: string; filed: string; url: string};
  guidance?: {low: number; high: number; period_end: string; published: string; basis: string; url: string; transcript: string; prior_comparable_revenue: number};
  sources: {label: string; url: string; note?: string; retrieved_at?: string; raw_sha256?: string; extraction_sha256?: string}[];
};
export type Scenario = {id: string; model: string; baseline: Baseline; cases: Cases};
export type ValuationRead = {baseline: Baseline | null; annual?: Baseline | null; market?: Baseline['market']; gap: string | null; versions: {id: string; period: string}[]};

export function starterCases(base: Baseline): Cases {
  const margin = Math.round(base.ebit / base.revenue * 100);
  const reinvestment = Math.max(2, Math.round((base.capex - base.da) / base.revenue * 100) + 2);
  const nearTerm = base.model === ttmModel ? {guidance_override: null} : {};
  return {
    bear: {growth: 2, margin: Math.max(1, margin - 4), reinvestment: reinvestment + 1, wacc: 11, terminal: 1, rationale: '', ...nearTerm},
    base: {growth: 5, margin, reinvestment, wacc: 9, terminal: 2, rationale: '', ...nearTerm},
    bull: {growth: 8, margin: Math.min(80, margin + 3), reinvestment, wacc: 8, terminal: 3, rationale: '', ...nearTerm},
  };
}

export function calculate(base: Baseline, forecast: Forecast) {
  const ttm = base.model === ttmModel;
  if ((!ttm && base.model !== model) || base.currency !== 'USD' || base.revenue <= 0 || base.diluted <= 0
      || base.pretax <= 0 || base.tax < 0 || base.tax >= base.pretax) {
    return {error: 'The pinned baseline has an unsupported model, currency, tax basis or share count.'} as const;
  }
  for (const key of Object.keys(fields) as Field[]) {
    const {label, min, max} = fields[key];
    if (!Number.isFinite(forecast[key]) || forecast[key] < min || forecast[key] > max) {
      return {error: `${label} must be between ${min}% and ${max}%.`} as const;
    }
  }
  if (forecast.wacc <= forecast.terminal) return {error: 'WACC must exceed terminal growth.'} as const;
  if (forecast.terminal > 0 && forecast.reinvestment === 0) {
    return {error: 'Positive terminal growth requires reinvestment.'} as const;
  }
  const discount = forecast.wacc / 100;
  const perpetuityGrowth = forecast.terminal / 100;
  const taxRate = base.tax / base.pretax;
  const projected = (period: string, revenue: number, time: number, fraction = 1) => {
    const ebit = revenue * forecast.margin / 100;
    const nopat = ebit * (1 - taxRate);
    const reinvestment = revenue * forecast.reinvestment / 100;
    const fcff = nopat - reinvestment;
    return {period, revenue, ebit, nopat, reinvestment, fcff, remaining: fcff * fraction, pv: fcff * fraction / (1 + discount) ** time};
  };
  const annualGrowth = 1 + forecast.growth / 100;
  let offset = 0;
  const nearTerm = [];
  if (ttm) {
    const ends = base.forecast_quarter_ends;
    const asOf = Date.parse(base.valuation_date ?? '');
    const days = 86_400_000;
    if (!Number.isFinite(asOf) || !ends || ends.length !== 4 || base.quarters?.length !== 4) {
      return {error: 'The pinned fiscal forecast calendar is incomplete.'} as const;
    }
    const guidance = base.guidance;
    const override = forecast.guidance_override;
    if (override != null && (!guidance || !Number.isFinite(override) || override < -50 || override > 100)) {
      return {error: 'Next-quarter revenue growth override must be between −50% and 100%.'} as const;
    }
    offset = (Date.parse(ends[3]) - asOf) / (365.25 * days) - 1;
    for (let i=0; i<4; i++) {
      const end = Date.parse(ends[i]);
      const firstEnd = new Date(end);
      const firstStart = Date.UTC(firstEnd.getUTCFullYear(),firstEnd.getUTCMonth()-2,0);
      const start = i === 0 ? firstStart : Date.parse(ends[i-1]);
      if (!Number.isFinite(end) || end <= Math.max(start, asOf)) return {error: 'The fiscal window is invalid.'} as const;
      const pct = guidance && i === 0 && guidance.period_end === ends[i] && Date.parse(guidance.published) < asOf + days
        ? override ?? (guidance.low + guidance.high) / 2 : forecast.growth;
      const revenue = base.quarters[i].revenue * (1 + pct / 100);
      nearTerm.push(projected(ends[i], revenue, (end-asOf)/(365.25*days), (end-Math.max(start,asOf))/(end-start)));
    }
  }
  const rows = [...nearTerm, ...Array.from({length: ttm ? 4 : 5}, (_, index) => {
    const year = index + (ttm ? 2 : 1);
    return projected(`FY${base.year + year}`, base.revenue * annualGrowth ** year, year + offset);
  })];
  const last = rows[rows.length-1];
  const terminalCash = last.fcff * (1 + perpetuityGrowth);
  if (!(terminalCash > 0)) return {error: 'Terminal free cash flow must be positive.'} as const;
  const terminalValue = terminalCash / (discount - perpetuityGrowth);
  const terminalPv = terminalValue / (1 + discount) ** (5 + offset);
  const forecastPv = rows.reduce((total, row) => total + row.pv, 0);
  const enterprise = forecastPv + terminalPv;
  const eligibleInvestments = base.short_investments - base.restricted_investments;
  const netDebt = base.debt + (base.other_financing ?? 0) - base.cash - eligibleInvestments;
  const equity = enterprise - netDebt + (base.long_investments ?? 0);
  const perShare = equity / base.diluted;
  if (!Number.isFinite(perShare)) return {error: 'The valuation could not be calculated.'} as const;
  return {rows, forecastPv, terminalCash, terminalValue, terminalPv, enterprise, netDebt, equity, perShare,
    terminalShare: terminalPv / enterprise,
    impliedReturn: last.reinvestment > 0 ? perpetuityGrowth * last.nopat / last.reinvestment : null};
}
