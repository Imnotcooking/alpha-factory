import { dateAt, instruments, market, type Replay } from "./operations-replay";
export const watchlist = (state: Replay) => state.watchlist ?? [market.seedPlan.symbol, "SIM-EQ-005", "SIM-EQ-015"];
export const filings = (symbol: string) => (market.filings as Record<string, typeof market.filings["SIM-EQ-001"]>)[symbol] ?? [];
export function events(symbols: string[]) {
  const statements = symbols.flatMap((symbol) => filings(symbol)
    .filter((row) => row.published >= "2025-07-01" && row.published < "2026-04-01")
    .map((row) => ({ id: `${symbol}-${row.period}`, symbol, date: row.published,
      description: `${instruments[symbol].name} published statements for ${row.period}` })))
  const dividends = market.dividendScenarios.filter(row => symbols.includes(row.symbol)).map(row => ({
    id: `${row.symbol}-dividend`, symbol: row.symbol, date: row.date,
    description: `${instruments[row.symbol].name} · illustrative dividend`, dividend: row,
  }));
  return [...statements.map(row => ({ ...row, dividend: undefined })), ...dividends]
    .sort((a, b) => a.date.localeCompare(b.date) || a.id.localeCompare(b.id));
}
export function nextEvents(state: Replay, symbols: string[]) {
  const date = dateAt(state);
  return events(symbols).filter((event) => event.date >= date);
}
